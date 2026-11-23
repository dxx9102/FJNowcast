"""Regression and structural losses with broadcastable validity masks."""

from __future__ import annotations

import torch
from torch.nn import functional as F

SEVERE_CHANNELS: tuple[int, ...] = (4, 5, 6, 7)
SEVERE_SCALES: tuple[float, ...] = (35.0, 40.0, 70.0, 100.0)


def broadcast_valid_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Normalize common [B,H,W], [B,1,H,W], and full mask forms."""

    if mask.dtype != torch.bool:
        raise TypeError("valid_mask must use torch.bool")
    while mask.ndim < target.ndim:
        mask = mask.unsqueeze(1)
    try:
        return torch.broadcast_to(mask, target.shape)
    except RuntimeError as exc:
        raise ValueError("valid_mask is not broadcastable to target") from exc


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    weights = mask.to(values.dtype)
    denominator = weights.sum().clamp_min(1.0)
    return (values * weights).sum() / denominator


def severe_to_unit(data: torch.Tensor, channels: tuple[int, ...] = SEVERE_CHANNELS) -> torch.Tensor:
    """Map physical severe-weather channels to the bounded ``[0,1]`` range."""

    if data.ndim != 5 or data.shape[1] != 1 or data.shape[2] < max(channels, default=-1) + 1:
        raise ValueError("severe fields expect [B,1,8,H,W] tensors")
    scales = torch.tensor(SEVERE_SCALES, dtype=data.dtype, device=data.device)
    lookup = {channel: index for index, channel in enumerate(SEVERE_CHANNELS)}
    try:
        selected_scales = torch.stack([scales[lookup[channel]] for channel in channels])
    except KeyError as exc:
        raise ValueError(f"unsupported severe channel {exc.args[0]}") from exc
    values = data[:, 0, list(channels)]
    # The validity mask removes missing observations; sanitising here also
    # keeps a malformed prediction from poisoning SSIM/LPIPS with NaNs.
    values = torch.nan_to_num(values, nan=0.0, posinf=1.0e12, neginf=0.0)
    return (values / selected_scales.reshape(1, -1, 1, 1)).clamp(0.0, 1.0)


def charbonnier_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Charbonnier regression over all eight channels."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    mask = broadcast_valid_mask(valid_mask, target)
    return masked_mean(torch.sqrt((prediction - target).square() + epsilon**2), mask)


def _gaussian_window(size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coordinates = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    kernel = torch.exp(-(coordinates**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    window = kernel[:, None] * kernel[None, :]
    return window.expand(channels, 1, size, size)


def _ssim_map(prediction: torch.Tensor, target: torch.Tensor, *, data_range: float = 1.0) -> torch.Tensor:
    channels = prediction.shape[1]
    window = _gaussian_window(11, 1.5, channels, prediction.device, prediction.dtype)
    padding = 5
    mean_pred = F.conv2d(prediction, window, padding=padding, groups=channels)
    mean_target = F.conv2d(target, window, padding=padding, groups=channels)
    mean_pred_sq = mean_pred.square()
    mean_target_sq = mean_target.square()
    covariance = F.conv2d(prediction * target, window, padding=padding, groups=channels) - mean_pred * mean_target
    variance_pred = F.conv2d(prediction.square(), window, padding=padding, groups=channels) - mean_pred_sq
    variance_target = F.conv2d(target.square(), window, padding=padding, groups=channels) - mean_target_sq
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    numerator = (2 * mean_pred * mean_target + c1) * (2 * covariance + c2)
    denominator = (mean_pred_sq + mean_target_sq + c1) * (variance_pred + variance_target + c2)
    result = numerator / denominator.clamp_min(1e-12)
    return torch.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)


def ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    channels: tuple[int, ...] = (4, 5, 6, 7),
) -> torch.Tensor:
    """Mean 11-pixel Gaussian-window SSIM loss over WS/GS/CR/TP."""

    if prediction.ndim != 5 or prediction.shape != target.shape:
        raise ValueError("SSIM expects prediction and target with shape [B,1,8,H,W]")
    selected_prediction = severe_to_unit(prediction, channels)
    selected_target = severe_to_unit(target, channels)
    result = 1.0 - _ssim_map(selected_prediction, selected_target, data_range=1.0)
    selected_mask = broadcast_valid_mask(valid_mask, target)[:, 0, list(channels)]
    return masked_mean(result, selected_mask)
