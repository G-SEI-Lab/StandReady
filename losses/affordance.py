"""Task-arm balanced standing objectives and distributed microbatch scaling."""
import torch
import torch.nn.functional as F


LOSS_KEYS = ('loss_score', 'loss_valid', 'loss_angle')


def normalize_unit_vector(
    cos_x: torch.Tensor,
    sin_x: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize cos/sin pairs onto the unit circle."""
    norm = torch.sqrt(cos_x.float() ** 2 + sin_x.float() ** 2 + eps)
    return cos_x.float() / norm, sin_x.float() / norm


def weighted_sample_mean(
    values: torch.Tensor,
    sample_weights: torch.Tensor,
    valid_samples: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean of sample-weighted values, optionally excluding invalid samples."""
    weights = sample_weights.to(device=values.device, dtype=values.dtype).view(-1)
    if values.ndim != 1 or weights.numel() != values.numel():
        raise ValueError(
            "sample_weights must have one value per sample; "
            f"got values={tuple(values.shape)}, weights={tuple(weights.shape)}"
        )
    if (weights < 0).any() or not torch.isfinite(weights).all():
        raise ValueError("sample_weights must be finite and non-negative")
    if valid_samples is not None:
        valid = valid_samples.to(device=values.device, dtype=values.dtype)
        weights = weights * valid
        count = valid.sum()
    else:
        count = values.new_tensor(values.numel())
    # Dataset-wide mean(weight) is one. Dividing by sample count keeps the
    # expected gradient scale stable even for single-task mini-batches.
    return (values * weights).sum() / count.clamp_min(1.0)


def logical_denominators(batch):
    n = len(batch['label_valid'])
    angle = ((batch['floor_mask'] > .5) & (batch['angle_valid_gt'] > .5)).any(1).sum().item()
    return [n, n, angle]


def loss_factors(cfg):
    return (1., float(cfg.valid_weight), float(cfg.angle_weight))


def micro_loss(losses, counts, global_counts, loss_config, world_size):
    """Undo DDP rank averaging and normalize each term over the full logical batch."""
    return sum(losses[key] * (world_size * count / max(total, 1)) * factor
               for key, count, total, factor in zip(LOSS_KEYS, counts, global_counts, loss_factors(loss_config)))


def compute_losses(outputs, batch, cfg):
    weights = batch['task_arm_loss_weight']
    floor = batch['floor_mask'].float()
    scores = batch['affordance_gt'].float()
    valid = batch['angle_valid_gt'].float()
    counts = floor.sum(dim=1)

    def reduce_points(point_loss):
        per_sample = (point_loss * floor).sum(dim=1) / counts.clamp_min(1.)
        return weighted_sample_mean(per_sample, weights, counts > 0)

    logits = outputs['score_logits'].squeeze(-1).float()
    score_loss = reduce_points(F.smooth_l1_loss(
        logits.sigmoid(), scores, beta=float(cfg.smooth_l1_beta), reduction='none'))
    valid_loss = reduce_points(F.binary_cross_entropy_with_logits(
        outputs['angle_valid_logits'].squeeze(-1).float(), valid, reduction='none'))

    # Aggregate the predicted yaw over valid points using the target affordance.
    cos_pred = outputs['cos_theta'].squeeze(-1).float()
    sin_pred = outputs['sin_theta'].squeeze(-1).float()
    cos_gt_b, sin_gt_b = normalize_unit_vector(batch['cos_theta_gt'], batch['sin_theta_gt'])
    valid_angle_mask = (floor > .5) & (valid > .5)
    has_valid = valid_angle_mask.any(dim=1)
    if has_valid.any():
        w_base = scores.clamp(min=0.)
        w = w_base * valid_angle_mask.float()
        w_sum = w.sum(dim=1, keepdim=True)

        # If selected weights are all zero for a valid sample, fallback to uniform valid points.
        # This prevents division-by-zero and avoids silently creating a zero vector.
        uniform_w = valid_angle_mask.float()
        zero_weight_rows = w_sum <= 1e-6
        w = torch.where(zero_weight_rows, uniform_w, w)
        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)

        cos_pred_agg = (cos_pred * w).sum(dim=1, keepdim=True) / w_sum
        sin_pred_agg = (sin_pred * w).sum(dim=1, keepdim=True) / w_sum
        cos_pred_agg, sin_pred_agg = normalize_unit_vector(cos_pred_agg, sin_pred_agg)

        # Take the first valid GT angle in each sample. This assumes angle GT is sample-level
        # and repeated across valid points. If your GT is truly point-level, use point-wise loss.
        first_idx = valid_angle_mask.int().argmax(dim=1)
        batch_idx = torch.arange(cos_pred_agg.shape[0], device=cos_pred_agg.device)
        cos_gt_global = cos_gt_b[batch_idx, first_idx]
        sin_gt_global = sin_gt_b[batch_idx, first_idx]

        # Force 1D to avoid accidental [N] x [N, 1] broadcasting.
        cos_pred_valid = cos_pred_agg[has_valid].view(-1)
        sin_pred_valid = sin_pred_agg[has_valid].view(-1)
        cos_gt_valid = cos_gt_global[has_valid].view(-1)
        sin_gt_valid = sin_gt_global[has_valid].view(-1)

        dot = cos_pred_valid * cos_gt_valid + sin_pred_valid * sin_gt_valid
        angle_loss = weighted_sample_mean(1. - dot.clamp(-1., 1.), weights[has_valid])
    else:
        angle_loss = cos_pred.sum() * 0.

    return (dict(loss_score=score_loss, loss_valid=valid_loss, loss_angle=angle_loss),
            [len(weights), len(weights), int(has_valid.sum().item())])
