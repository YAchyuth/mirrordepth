"""Training losses (PLAN.md 5.4): scale/shift-invariant L1 + multi-scale gradient matching
(both on the same per-image aligned prediction, MiDaS-style), mirror pixel weighting,
keep-what-works distillation outside the mirror, and (E4) an auxiliary mask-head loss.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def solve_scale_shift(pred: torch.Tensor, target: torch.Tensor,
                       valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image least squares over valid pixels, UNWEIGHTED -- matching the eval protocol
    (PLAN.md section 6: "using valid pixels of the whole image ... so the mirror can't cheat").
    Mirror weighting belongs in the loss aggregation (below), not in the alignment itself:
    weighting the alignment solve would let the network trade a worse global scale/shift for a
    better-looking *weighted* training loss, while validation (which aligns unweighted) would
    see it as worse -- train and eval would then be optimizing two different things.
    pred, target, valid: (B, H, W)."""
    m = valid.float()
    a00 = (m * pred * pred).sum(dim=(1, 2))
    a01 = (m * pred).sum(dim=(1, 2))
    a11 = m.sum(dim=(1, 2))
    b0 = (m * pred * target).sum(dim=(1, 2))
    b1 = (m * target).sum(dim=(1, 2))
    det = a00 * a11 - a01 * a01
    det = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
    s = (a11 * b0 - a01 * b1) / det
    t = (-a01 * b0 + a00 * b1) / det
    return s, t


def align(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    s, t = solve_scale_shift(pred, target, valid)
    return s[:, None, None] * pred + t[:, None, None]


def weighted_l1(aligned_pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
                 valid: torch.Tensor) -> torch.Tensor:
    m = valid.float() * weight
    diff = (aligned_pred - target).abs() * m
    return (diff.sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1e-6)).mean()


def gradient_matching_loss(aligned_pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
                            valid: torch.Tensor, num_scales: int = 4) -> torch.Tensor:
    """MiDaS-style multi-scale gradient matching on the residual, weighted by `weight`."""
    m = valid.float() * weight
    diff = (aligned_pred - target) * m
    total = diff.new_zeros(())
    for scale in range(num_scales):
        if scale > 0:
            diff = F.avg_pool2d(diff.unsqueeze(1), 2).squeeze(1)
        grad_x = diff[:, :, :-1] - diff[:, :, 1:]
        grad_y = diff[:, :-1, :] - diff[:, 1:, :]
        total = total + grad_x.abs().mean() + grad_y.abs().mean()
    return total / num_scales


def mirror_weight_map(mirror_mask: torch.Tensor, w_mirror: float) -> torch.Tensor:
    return torch.where(mirror_mask > 0, torch.full_like(mirror_mask, w_mirror, dtype=torch.float32),
                        torch.ones_like(mirror_mask, dtype=torch.float32))


def distillation_loss(aligned_pred: torch.Tensor, teacher_orig_disp: torch.Tensor,
                       non_mirror_valid: torch.Tensor) -> torch.Tensor:
    """Outside the mirror, pull the student back toward the frozen teacher's prediction on the
    *original* image, so it doesn't regress on normal regions while learning the mirror."""
    diff = (aligned_pred - teacher_orig_disp).abs() * non_mirror_valid.float()
    denom = non_mirror_valid.float().sum(dim=(1, 2)).clamp_min(1e-6)
    return (diff.sum(dim=(1, 2)) / denom).mean()


def mask_head_loss(pred_logits: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
    """E4 only: BCE + Dice for the auxiliary mirror-mask head."""
    bce = F.binary_cross_entropy_with_logits(pred_logits, gt_mask)
    prob = torch.sigmoid(pred_logits)
    inter = (prob * gt_mask).sum(dim=(1, 2))
    union = prob.sum(dim=(1, 2)) + gt_mask.sum(dim=(1, 2))
    dice = 1.0 - (2 * inter + 1.0) / (union + 1.0)
    return bce + dice.mean()
