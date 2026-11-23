"""Strict tensor schema used at the model and training boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class NowcastBatch:
    """A single-step teacher-forcing batch.

    ``valid_mask`` is boolean and may use any shape broadcastable to ``target``.
    The explicit checks here prevent silent channel/time shifts at model boundaries.
    """

    history: torch.Tensor
    target: torch.Tensor
    tp_class: torch.Tensor
    step: torch.Tensor
    hour: torch.Tensor
    doy: torch.Tensor
    valid_mask: torch.Tensor

    def __post_init__(self) -> None:
        self.validate()

    @property
    def batch_size(self) -> int:
        return int(self.history.shape[0])

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return int(self.history.shape[-2]), int(self.history.shape[-1])

    def validate(self) -> None:
        tensors = {
            "history": self.history,
            "target": self.target,
            "tp_class": self.tp_class,
            "step": self.step,
            "hour": self.hour,
            "doy": self.doy,
            "valid_mask": self.valid_mask,
        }
        for name, value in tensors.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
        if self.history.ndim != 5 or self.target.ndim != 5:
            raise ValueError("history and target must have shape [B,T,C,H,W]")
        batch, frames, channels, height, width = self.history.shape
        if (frames, channels) != (3, 78):
            raise ValueError(f"history must have [B,3,78,H,W], got {tuple(self.history.shape)}")
        if tuple(self.target.shape) != (batch, 1, 8, height, width):
            raise ValueError("target must have shape [B,1,8,H,W] matching history")
        if self.history.dtype != torch.float32 or self.target.dtype != torch.float32:
            raise TypeError("history and target must use torch.float32")
        if self.tp_class.shape != (batch, height, width):
            raise ValueError("tp_class must have shape [B,H,W]")
        if self.tp_class.dtype != torch.int64:
            raise TypeError("tp_class must use torch.int64")
        if torch.any((self.tp_class < 0) | (self.tp_class > 10)):
            raise ValueError("tp_class values must be in [0,10]")
        for name, value in (("step", self.step), ("hour", self.hour), ("doy", self.doy)):
            if value.shape != (batch,) or value.dtype != torch.float32:
                raise TypeError(f"{name} must have shape [B] and dtype torch.float32")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
        if self.valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask must use torch.bool")
        mask = self.valid_mask
        while mask.ndim < self.target.ndim:
            mask = mask.unsqueeze(1)
        try:
            torch.broadcast_shapes(tuple(mask.shape), tuple(self.target.shape))
        except RuntimeError as exc:
            raise ValueError("valid_mask must be broadcastable to target") from exc

    def to(self, *args: Any, **kwargs: Any) -> NowcastBatch:
        """Move every tensor and return a validated batch."""

        values = {name: getattr(self, name).to(*args, **kwargs) for name in self.__dataclass_fields__}
        return NowcastBatch(**values)

    def as_dict(self) -> dict[str, torch.Tensor]:
        """Return named tensors for collators and checkpoint diagnostics."""

        return {name: getattr(self, name) for name in self.__dataclass_fields__}
