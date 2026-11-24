"""Threshold metrics, FSS, and radial PSD for synthetic and real-data evaluation."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

import torch
from torch.nn import functional as F


def _broadcast_mask(mask: torch.Tensor, target: torch.Tensor, *, name: str) -> torch.Tensor:
    """Broadcast a boolean mask while accepting common batch/channel forms."""

    if mask.dtype != torch.bool:
        if name == "station_mask":
            mask = mask.bool()
        else:
            raise TypeError(f"{name} must use torch.bool")
    if mask.device != target.device:
        raise ValueError(f"{name} and values must be on the same device")
    if mask.ndim > target.ndim:
        raise ValueError(f"{name} is not broadcastable to values")
    missing = target.ndim - mask.ndim
    # Trying every placement of singleton dimensions handles both [H,W] and
    # batch-aware [B,H,W] masks for [B,T,H,W] metric inputs.
    for positions in combinations(range(target.ndim), missing):
        position_set = set(positions)
        shape = []
        source_index = 0
        for axis in range(target.ndim):
            if axis in position_set:
                shape.append(1)
            else:
                shape.append(mask.shape[source_index])
                source_index += 1
        try:
            return torch.broadcast_to(mask.reshape(shape), target.shape)
        except RuntimeError:
            continue
    raise ValueError(f"{name} with shape {tuple(mask.shape)} is not broadcastable to {tuple(target.shape)}")


def _effective_mask(
    values: torch.Tensor,
    station_mask: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    mask = torch.ones_like(values, dtype=torch.bool)
    if station_mask is not None:
        mask &= _broadcast_mask(station_mask, values, name="station_mask")
    if valid_mask is not None:
        mask &= _broadcast_mask(valid_mask, values, name="valid_mask")
    return mask


def _boolean_mask(
    values: torch.Tensor,
    threshold: float,
    station_mask: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    return (values >= threshold) & _effective_mask(values, station_mask, valid_mask)


def _distributed_sum(values: torch.Tensor) -> torch.Tensor:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
    return values


def _ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
    """Return zero for an undefined ratio instead of hiding it with a clamp."""

    if float(denominator) == 0.0:
        return 0.0
    return float(numerator / denominator)


def threshold_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    *,
    station_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Return CSI/POD/FAR/BIAS with explicit zero-denominator handling.

    ``station_mask`` and ``valid_mask`` may be spatial, batch-aware, or
    directly broadcastable to ``prediction``.  Distributed workers reduce the
    hit, false-alarm, and miss counts before ratios are calculated.
    """

    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have matching shapes")
    predicted = _boolean_mask(prediction, threshold, station_mask, valid_mask)
    observed = _boolean_mask(target, threshold, station_mask, valid_mask)
    counts = torch.stack(
        (
            (predicted & observed).sum(dtype=torch.float64),
            (predicted & ~observed).sum(dtype=torch.float64),
            ((~predicted) & observed).sum(dtype=torch.float64),
        )
    )
    true_positive, false_positive, false_negative = _distributed_sum(counts)
    csi_denominator = true_positive + false_positive + false_negative
    pod_denominator = true_positive + false_negative
    far_denominator = true_positive + false_positive
    bias_denominator = true_positive + false_negative
    return {
        "CSI": _ratio(true_positive, csi_denominator),
        "POD": _ratio(true_positive, pod_denominator),
        "FAR": _ratio(false_positive, far_denominator),
        "BIAS": _ratio(true_positive + false_positive, bias_denominator),
        "hits": float(true_positive),
        "false_alarms": float(false_positive),
        "misses": float(false_negative),
    }


def fractions_skill_score(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    window: int,
    *,
    station_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> float:
    """Compute FSS from fractional exceedance fields for one spatial window."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have matching shapes")
    if window <= 0 or window % 2 == 0:
        raise ValueError("FSS window must be a positive odd number")
    effective = _effective_mask(prediction, station_mask, valid_mask)
    predicted = (prediction >= threshold).to(torch.float32)
    observed = (target >= threshold).to(torch.float32)
    if predicted.ndim == 2:
        predicted, observed = predicted[None, None], observed[None, None]
    elif predicted.ndim == 3:
        predicted, observed = predicted[:, None], observed[:, None]
    elif predicted.ndim != 4:
        raise ValueError("FSS expects [H,W], [B,H,W], or [B,C,H,W] fields")
    effective = effective.to(torch.float32)
    if effective.ndim == 2:
        effective = effective[None, None]
    elif effective.ndim == 3:
        effective = effective[:, None]
    padding = window // 2
    # FSS fractions are event counts divided by the number of valid points in
    # each neighbourhood. Padding is excluded, as are invalid/station-mask
    # locations; neighbourhoods with no valid points are excluded entirely.
    valid_count = F.avg_pool2d(effective, window, stride=1, padding=padding) * (window * window)
    pred_events = F.avg_pool2d(predicted * effective, window, stride=1, padding=padding) * (window * window)
    obs_events = F.avg_pool2d(observed * effective, window, stride=1, padding=padding) * (window * window)
    pred_fraction = torch.where(
        valid_count > 0, pred_events / valid_count.clamp_min(1.0), torch.zeros_like(pred_events)
    )
    obs_fraction = torch.where(
        valid_count > 0, obs_events / valid_count.clamp_min(1.0), torch.zeros_like(obs_events)
    )
    neighbourhood_valid = valid_count > 0
    numerator = ((pred_fraction - obs_fraction).square() * neighbourhood_valid).sum(dtype=torch.float64)
    denominator = (
        (pred_fraction.square() * neighbourhood_valid).sum(dtype=torch.float64)
        + (obs_fraction.square() * neighbourhood_valid).sum(dtype=torch.float64)
    )
    reduced = _distributed_sum(torch.stack((numerator, denominator)))
    if float(reduced[1]) == 0.0:
        # Identical empty fields have perfect neighborhood agreement; an empty
        # effective mask has no information and is reported as zero instead.
        return 1.0 if float(reduced[0]) == 0.0 and _effective_mask(prediction, station_mask, valid_mask).any() else 0.0
    return float(1.0 - reduced[0] / reduced[1])


def radial_psd(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return radial spatial frequencies and the mean 2-D power spectrum."""

    if field.ndim != 2:
        raise ValueError("PSD expects a single two-dimensional field")
    centered = field - field.mean()
    spectrum = torch.fft.fftshift(torch.fft.fft2(centered)).abs().square()
    height, width = field.shape
    y = torch.arange(height, device=field.device) - height // 2
    x = torch.arange(width, device=field.device) - width // 2
    radius = torch.sqrt(y[:, None].square() + x[None, :].square()).floor().to(torch.int64)
    radius_max = int(radius.max())
    values = []
    frequencies = []
    for index in range(radius_max + 1):
        mask = radius == index
        if mask.any():
            values.append(spectrum[mask].mean())
            frequencies.append(float(index) / max(height, width))
    return torch.tensor(frequencies, device=field.device), torch.stack(values)


def evaluate_thresholds(
    prediction: torch.Tensor,
    target: torch.Tensor,
    thresholds: Iterable[float],
    *,
    station_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> dict[float, dict[str, float]]:
    """Evaluate every configured threshold using the same effective mask."""

    return {
        float(threshold): threshold_metrics(
            prediction,
            target,
            float(threshold),
            station_mask=station_mask,
            valid_mask=valid_mask,
        )
        for threshold in thresholds
    }
