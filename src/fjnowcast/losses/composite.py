"""The six-term FuXi-Nowcast training objective."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from fjnowcast.losses.balanced import BalancedL1EMA, balanced_l1_loss
from fjnowcast.losses.basic import charbonnier_loss, ssim_loss
from fjnowcast.losses.classification import dice_loss, focal_loss
from fjnowcast.losses.perceptual import lpips_style_loss


@dataclass(frozen=True)
class LossWeights:
    charbonnier: float = 1.0
    balanced_l1: float = 0.20
    lpips: float = 0.10
    ssim: float = 0.05
    focal: float = 0.10
    dice: float = 0.10


class NowcastLoss(nn.Module):
    """Compute all losses and return a named dictionary including ``total``."""

    def __init__(
        self,
        weights: LossWeights | None = None,
        *,
        balanced_state: BalancedL1EMA | None = None,
        feature_extractor: Callable[[torch.Tensor], object] | nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.weights = weights or LossWeights()
        self.balanced_state = balanced_state or BalancedL1EMA()
        self.feature_extractor = feature_extractor
        if self.weights.lpips and feature_extractor is None:
            raise RuntimeError("LPIPS loss is enabled but no frozen feature extractor was supplied")
        if isinstance(feature_extractor, nn.Module):
            for parameter in feature_extractor.parameters():
                parameter.requires_grad_(False)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        tp_logits: torch.Tensor | None,
        tp_class: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        values: dict[str, torch.Tensor] = {}
        values["charbonnier"] = charbonnier_loss(prediction, target, valid_mask)
        values["balanced_l1"] = balanced_l1_loss(prediction, target, tp_class, valid_mask, self.balanced_state)
        if self.weights.lpips:
            values["lpips"] = lpips_style_loss(
                prediction,
                target,
                valid_mask,
                feature_extractor=self.feature_extractor,
            )
        else:
            values["lpips"] = prediction.new_zeros(())
        values["ssim"] = ssim_loss(prediction, target, valid_mask)
        if tp_logits is None:
            if self.weights.focal or self.weights.dice:
                raise ValueError("tp_logits are required when focal or dice loss is enabled")
            values["focal"] = prediction.new_zeros(())
            values["dice"] = prediction.new_zeros(())
        else:
            values["focal"] = focal_loss(tp_logits, tp_class, valid_mask)
            values["dice"] = dice_loss(tp_logits, tp_class, valid_mask)
        values["total"] = (
            self.weights.charbonnier * values["charbonnier"]
            + self.weights.balanced_l1 * values["balanced_l1"]
            + self.weights.lpips * values["lpips"]
            + self.weights.ssim * values["ssim"]
            + self.weights.focal * values["focal"]
            + self.weights.dice * values["dice"]
        )
        return values
