"""Robot-conditioned standing prediction from scene and instruction tokens."""
from __future__ import annotations

import torch
from torch import nn

from model.layers import PointEncoder, FloorDecoder, CrossAttentionFFNBlock
from utils.geometry import STRUCTURE_FEATURE_DIM


class RobotStructureEncoder(nn.Module):
    def __init__(self, output_dim=512, hidden_dim=128, layers=2, heads=4, max_joints=7, drop=.1):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(STRUCTURE_FEATURE_DIM, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.order = nn.Parameter(torch.randn(max_joints + 1, hidden_dim) * .02)
        self.scale_projection = nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        layer = nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 2,
                    dropout=drop, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim))

    def forward(self, features, token_mask, scene_scale):
        values = features.float().clone()
        scale = scene_scale.float().reshape(-1, 1, 1)
        # Metric link translations/anchors relate directly to normalized scene lengths.
        values[..., :3] = values[..., :3] / scale
        values[..., 9:12] = values[..., 9:12] / scale
        tokens = self.projection(values) + self.order[None]
        scale_token = self.scale_projection(scene_scale.float().log().reshape(-1, 1, 1))
        tokens = torch.cat((tokens, scale_token), 1)
        mask = torch.cat((token_mask.bool(), torch.ones_like(token_mask[:, :1], dtype=torch.bool)), 1)
        tokens = self.encoder(tokens, src_key_padding_mask=~mask)
        return self.output(tokens).masked_fill(~mask[..., None], 0), mask


class MaskedContextBlock(nn.Module):
    def __init__(self, dim=512, heads=8, mlp_ratio=4., drop=.1):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_ffn = [nn.LayerNorm(dim) for _ in range(3)]
        self.attention = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.ffn = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(drop))

    def forward(self, tokens, context, valid):
        q, kv = self.norm_q(tokens), self.norm_kv(context)
        attended, _ = self.attention(q, kv, kv, key_padding_mask=~valid, need_weights=False)
        tokens = tokens + self.drop(attended)
        return tokens + self.ffn(self.norm_ffn(tokens))


class StandingPredictor(nn.Module):
    def __init__(self, N_p=64, emb_dim=512, q_dim=768, max_joints=7,
                 num_heads=8, num_global_instr_layers=2, num_floor_context_layers=8,
                 mlp_ratio=4., drop=.1, structure_dim=128, structure_layers=2,
                 structure_heads=4):
        super().__init__()
        if emb_dim != 512:
            raise ValueError('Current PointNet++/floor decoder uses emb_dim=512')
        self.max_joints, self.q_dim = max_joints, q_dim
        self.point_encoder_global = PointEncoder(6, N_p)
        self.point_encoder_floor = PointEncoder(6, N_p)
        self.instr_proj = nn.Sequential(nn.LayerNorm(q_dim), nn.Linear(q_dim, emb_dim),
                            nn.GELU(), nn.Linear(emb_dim, emb_dim), nn.LayerNorm(emb_dim))
        self.robot_encoder = RobotStructureEncoder(emb_dim, structure_dim, structure_layers,
                                                    structure_heads, max_joints, drop)
        self.global_instr_blocks = nn.ModuleList(CrossAttentionFFNBlock(emb_dim, num_heads, mlp_ratio, drop)
                                                for _ in range(num_global_instr_layers))
        self.floor_context_blocks = nn.ModuleList(MaskedContextBlock(emb_dim, num_heads, mlp_ratio, drop)
                                                 for _ in range(num_floor_context_layers))
        self.decoder = FloorDecoder(emb_dim, 6)

    def forward(self, q_tokens, global_pc, floor_pc, robot_structure, robot_token_mask, scene_scale):
        if robot_structure.shape[1:] != (self.max_joints + 1, STRUCTURE_FEATURE_DIM):
            raise ValueError('Robot token shape differs from model max_joints')
        if q_tokens.ndim != 3 or q_tokens.shape[-1] != self.q_dim:
            raise ValueError('Unexpected instruction token shape')
        global_features, floor_features = self.point_encoder_global(global_pc), self.point_encoder_floor(floor_pc)
        global_tokens = global_features[-1][-1].transpose(1, 2).contiguous()
        floor_tokens = floor_features[-1][-1].transpose(1, 2).contiguous()
        instruction = self.instr_proj(q_tokens)
        robot_tokens, robot_mask = self.robot_encoder(robot_structure, robot_token_mask, scene_scale)
        for block in self.global_instr_blocks:
            global_tokens = block(global_tokens, instruction)
        scene = torch.cat((global_tokens, instruction), 1)
        scene_valid = torch.ones(scene.shape[:2], device=scene.device, dtype=torch.bool)
        context = torch.cat((robot_tokens, scene), 1)
        valid = torch.cat((robot_mask, scene_valid), 1)
        for block in self.floor_context_blocks:
            floor_tokens = block(floor_tokens, context, valid)
        floor_features[-1][-1] = floor_tokens.transpose(1, 2).contiguous()
        return self.decoder(floor_features, robot_tokens, robot_mask)
