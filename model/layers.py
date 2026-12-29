"""Point cloud encoders, floor decoder and attention blocks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


from model.pointnet2_utils import (
    PointNetSetAbstractionMsg,
    PointNetFeaturePropagation,
)


class SwapAxes(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.transpose(1, 2)


class PointEncoder(nn.Module):
    """PointNet++ encoder for a point cloud [B, C, N]."""

    def __init__(self, in_channels: int, N_p: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.N_p = N_p

        self.sa1 = PointNetSetAbstractionMsg(
            512,
            [0.1, 0.2, 0.4],
            [32, 64, 128],
            in_channels,
            [[32, 32, 64], [64, 64, 128], [64, 96, 128]],
        )

        self.sa2 = PointNetSetAbstractionMsg(
            128,
            [0.4, 0.8],
            [64, 128],
            128 + 128 + 64,
            [[128, 128, 256], [128, 196, 256]],
        )

        self.sa3 = PointNetSetAbstractionMsg(
            N_p,
            [0.2, 0.4],
            [16, 32],
            256 + 256,
            [[128, 128, 256], [128, 196, 256]],
        )

    def forward(self, pc):
        """
        Args:
            pc: [B, C, N]
                global_pc: C=6, xyzrgb
                floor_pc:  C=6, xyzrgb
        Returns:
            hierarchy:
                [
                    [l0_xyz, l0_points],
                    [l1_xyz, l1_points],
                    [l2_xyz, l2_points],
                    [l3_xyz, l3_points],
                ]
        """
        l0_xyz = pc[:, :3, :]
        l0_points = pc

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)

        return [
            [l0_xyz, l0_points],
            [l1_xyz, l1_points],
            [l2_xyz, l2_points],
            [l3_xyz, l3_points],
        ]


class FloorDecoder(nn.Module):
    """Decode floor branch only and output score, normalized angle, and valid logits."""

    def __init__(self, emb_dim: int = 512, floor_in_channels: int = 6):
        super().__init__()
        self.emb_dim = emb_dim
        self.floor_in_channels = floor_in_channels

        self.fp3 = PointNetFeaturePropagation(in_channel=512 + emb_dim, mlp=[768, 512])
        self.fp2 = PointNetFeaturePropagation(in_channel=320 + 512, mlp=[768, 512])
        self.fp1 = PointNetFeaturePropagation(in_channel=floor_in_channels + 512, mlp=[512, 512])

        # Shared per-point feature head.
        self.shared_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim // 8),
            SwapAxes(),
            nn.BatchNorm1d(emb_dim // 8),
            nn.ReLU(inplace=True),
            SwapAxes(),
        )

        # Independent task heads.
        self.score_head = nn.Linear(emb_dim // 8, 1)  # Affordance score logits.
        self.angle_head = nn.Linear(emb_dim // 8, 2)  # Raw cos/sin before normalization.
        self.valid_head = nn.Linear(emb_dim // 8, 1)  # Angle-valid logits.

        # The reference run initialized the propagation layers and heads twice
        # before adding FiLM. Replay the second draw to preserve seeded weights.
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                layer.reset_parameters()
        self.conditioner = nn.Linear(emb_dim, 2 * emb_dim)
        nn.init.zeros_(self.conditioner.weight)
        nn.init.zeros_(self.conditioner.bias)

    def forward(self, floor_feats, robot_tokens, robot_mask):
        p0, p1, p2, p3 = floor_feats
        up = self.fp3(p2[0], p3[0], p2[1], p3[1])
        up = self.fp2(p1[0], p2[0], p1[1], up)
        up = self.fp1(p0[0], p1[0], p0[1], up)
        pooled = (robot_tokens * robot_mask[..., None]).sum(1) / robot_mask.sum(1, keepdim=True).clamp_min(1)
        gamma, beta = self.conditioner(pooled).chunk(2, -1)
        up = up * (1 + gamma[:, :, None]) + beta[:, :, None]
        shared = self.shared_head(up.transpose(1, 2))
        score = self.score_head(shared)
        angle = self.angle_head(shared)
        valid = self.valid_head(shared)
        norm = angle.square().sum(-1, keepdim=True).add(1e-8).sqrt()
        return dict(score_logits=score, cos_theta=angle[..., :1] / norm,
                    sin_theta=angle[..., 1:] / norm, angle_valid_logits=valid)


class CrossAttention(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, attn_drop: float = 0.1, proj_drop: float = 0.1):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, dim * 2, bias=False)

        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, kv):
        """
        Args:
            q:  [B, Nq, C]
            kv: [B, Nk, C]
        Returns:
            [B, Nq, C]
        """
        B, Nq, C = q.shape
        _, Nk, _ = kv.shape

        q = (
            self.q(q)
            .reshape(B, Nq, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )  # [B, H, Nq, D]

        kv = (
            self.kv(kv)
            .reshape(B, Nk, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )  # [2, B, H, Nk, D]

        k = kv[0].contiguous()
        v = kv[1].contiguous()

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )

        x = x.transpose(1, 2).reshape(B, Nq, C).contiguous()
        return self.proj_drop(self.proj(x))


class CrossAttentionFFNBlock(nn.Module):
    """
    Transformer-style cross-attention block:

        x = x + CrossAttention(LN(x), LN(kv))
        x = x + FFN(LN(x))
    """

    def __init__(self, dim: int = 512, num_heads: int = 8, mlp_ratio: float = 2.0, drop: float = 0.1):
        super().__init__()

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

        self.attn = CrossAttention(
            dim=dim,
            num_heads=num_heads,
            attn_drop=drop,
            proj_drop=drop,
        )

        self.norm_ffn = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)

        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x, kv):
        x = x + self.attn(self.norm_q(x), self.norm_kv(kv))
        x = x + self.ffn(self.norm_ffn(x))
        return x
