"""Training losses and the composite objective."""

from fjnowcast.losses.balanced import BalancedL1EMA, balanced_l1_loss
from fjnowcast.losses.basic import charbonnier_loss, severe_to_unit, ssim_loss
from fjnowcast.losses.classification import dice_loss, focal_loss
from fjnowcast.losses.composite import LossWeights, NowcastLoss
from fjnowcast.losses.perceptual import build_lpips_extractor, load_frozen_lpips, lpips_style_loss

__all__ = [
    "BalancedL1EMA",
    "LossWeights",
    "NowcastLoss",
    "balanced_l1_loss",
    "charbonnier_loss",
    "dice_loss",
    "focal_loss",
    "lpips_style_loss",
    "load_frozen_lpips",
    "build_lpips_extractor",
    "severe_to_unit",
    "ssim_loss",
]
