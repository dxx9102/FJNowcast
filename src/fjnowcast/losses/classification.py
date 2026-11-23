"""TP focal and macro-Dice classification losses."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fjnowcast.losses.basic import broadcast_valid_mask


def _classification_mask(valid_mask: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Select the TP validity plane from either a full target mask or a 2-D mask."""

    if valid_mask.ndim == 5:
        if valid_mask.shape[1] != 1 or valid_mask.shape[2] <= 7:
            raise ValueError("full classification mask must have shape [B,1,8,H,W]")
        result = valid_mask[:, 0, 7]
        if tuple(result.shape) != tuple(logits.shape[0:1] + logits.shape[2:]):
            raise ValueError("classification mask spatial shape does not match logits")
        return result
    return broadcast_valid_mask(valid_mask, logits[:, :1]).squeeze(1)


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    gamma: float = 1.5,
    alpha: float = 0.25,
) -> torch.Tensor:
    if logits.ndim != 4 or logits.shape[1] != 11 or target.shape != logits.shape[0:1] + logits.shape[2:]:
        raise ValueError("focal loss expects logits [B,11,H,W] and target [B,H,W]")
    mask = _classification_mask(valid_mask, logits)
    logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
    target = target.clamp(0, logits.shape[1] - 1)
    log_probability = F.log_softmax(logits, dim=1)
    log_pt = log_probability.gather(1, target.unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    weight = alpha * (1 - pt).pow(gamma)
    return (-(weight * log_pt) * mask.to(log_pt.dtype)).sum() / mask.sum().clamp_min(1)


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if logits.ndim != 4 or logits.shape[1] != 11:
        raise ValueError("dice loss expects logits [B,11,H,W]")
    mask = _classification_mask(valid_mask, logits)
    logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
    probabilities = logits.softmax(dim=1)
    one_hot = F.one_hot(target.clamp(0, 10), num_classes=11).permute(0, 3, 1, 2).to(probabilities.dtype)
    valid = mask.unsqueeze(1).to(probabilities.dtype)
    probabilities = probabilities * valid
    one_hot = one_hot * valid
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice = (2 * intersection + epsilon) / (denominator + epsilon)
    return 1 - dice[1:].mean()
