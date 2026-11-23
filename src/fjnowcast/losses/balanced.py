"""Balanced L1 TP regression and its checkpointable EMA state."""

from __future__ import annotations

import torch
from torch import nn

from fjnowcast.losses.basic import broadcast_valid_mask

TP_BINS = 11


class BalancedL1EMA(nn.Module):
    """Track TP-bin frequencies and provide inverse-frequency square-root weights."""

    def __init__(self, bins: int = TP_BINS, momentum: float = 0.99, exponent: float = 0.5) -> None:
        super().__init__()
        if not 0 < momentum < 1 or exponent <= 0:
            raise ValueError("momentum must be in (0,1), exponent must be positive")
        self.bins = bins
        self.momentum = momentum
        self.exponent = exponent
        self.register_buffer("frequencies", torch.zeros(bins, dtype=torch.float32))

    def update(self, classes: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if classes.dtype != torch.int64 or classes.numel() == 0:
            raise TypeError("classes must be a non-empty int64 tensor")
        valid = torch.ones_like(classes, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
        # Build the reduction tensor on the EMA buffer's device.  NCCL cannot
        # reduce a CPU tensor, and a CPU-only criterion must still work with
        # the gloo backend used by tests.
        counts = torch.bincount(classes[valid].clamp(0, self.bins - 1), minlength=self.bins).to(
            device=self.frequencies.device, dtype=self.frequencies.dtype
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            backend = str(torch.distributed.get_backend()).lower()
            if "nccl" in backend and counts.device.type != "cuda":
                raise RuntimeError("NCCL BalancedL1EMA all_reduce requires a CUDA tensor")
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        with torch.no_grad():
            self.frequencies.mul_(self.momentum).add_(counts, alpha=1 - self.momentum)
        return counts

    def weights(self) -> torch.Tensor:
        return self.frequencies.clamp_min(1e-6).reciprocal().pow(self.exponent)


def balanced_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    tp_class: torch.Tensor,
    valid_mask: torch.Tensor,
    state: BalancedL1EMA,
) -> torch.Tensor:
    """Weighted TP absolute error normalized by the valid weight sum."""

    if prediction.ndim != 5 or prediction.shape[2] != 8 or prediction.shape != target.shape:
        raise ValueError("balanced L1 expects [B,1,8,H,W] prediction and target")
    expected_class_shape = (prediction.shape[0], prediction.shape[-2], prediction.shape[-1])
    if tp_class.ndim != 3 or tuple(tp_class.shape) != expected_class_shape:
        raise ValueError("tp_class must have shape [B,H,W]")
    mask = broadcast_valid_mask(valid_mask, target)[:, 0, 7]
    state.update(tp_class, mask)
    weights = state.weights().to(target.device)[tp_class.clamp(0, state.bins - 1)]
    error = torch.nan_to_num((prediction[:, 0, 7] - target[:, 0, 7]).abs(), nan=0.0, posinf=0.0, neginf=0.0)
    weighted = error * weights * mask.to(error.dtype)
    return weighted.sum() / (weights * mask.to(weights.dtype)).sum().clamp_min(1e-6)
