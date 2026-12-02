"""ONNX-compatible local and atmosphere normalization with explicit masks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from fjnowcast.data.manifest import LOCAL_CHANNELS
from fjnowcast.onnx_stream import extract_named_initializers

LOCAL_MEAN = (293.404083, 76.365128, -0.301362, 0.219227, 0.0, 0.0, 0.0, 0.0)
LOCAL_SCALE = (8.574564, 19.009989, 1.935705, 2.652941, 35.0, 40.0, 70.0, 100.0)
ONNX_CLIP_LIMIT = 3.3895314e38


def _stats_tensor(values: Sequence[float], reference: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(values, dtype=reference.dtype, device=reference.device)


def _broadcast_stats(values: torch.Tensor, data: torch.Tensor, channel_dim: int) -> torch.Tensor:
    dim = channel_dim if channel_dim >= 0 else data.ndim + channel_dim
    if dim < 0 or dim >= data.ndim or data.shape[dim] != values.numel():
        raise ValueError("statistics channel count does not match input")
    shape = [1] * data.ndim
    shape[dim] = values.numel()
    return values.reshape(shape)


def _finite_normalize(data: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor, channel_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(data)
    safe = torch.where(finite, data, torch.zeros_like(data))
    result = (safe - _broadcast_stats(mean, safe, channel_dim)) / _broadcast_stats(scale, safe, channel_dim)
    return torch.where(finite, result, torch.zeros_like(result)), finite


@dataclass
class LocalNormalizer:
    """Normalize the fixed eight local channels using published initializer values."""

    mean: tuple[float, ...] = LOCAL_MEAN
    scale: tuple[float, ...] = LOCAL_SCALE
    channels: tuple[str, ...] = LOCAL_CHANNELS

    def __post_init__(self) -> None:
        if len(self.mean) != len(self.channels) or len(self.scale) != len(self.channels):
            raise ValueError("local statistics must contain one value per channel")
        if any(value <= 0 for value in self.scale):
            raise ValueError("local scale values must be positive")

    def normalize(self, data: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
        return self.normalize_with_mask(data, channel_dim)[0]

    def normalize_with_mask(self, data: torch.Tensor, channel_dim: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        mean = _stats_tensor(self.mean, data)
        scale = _stats_tensor(self.scale, data)
        return _finite_normalize(data, mean, scale, channel_dim)

    def denormalize(self, data: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
        mean = _broadcast_stats(_stats_tensor(self.mean, data), data, channel_dim)
        scale = _broadcast_stats(_stats_tensor(self.scale, data), data, channel_dim)
        result = data * scale + mean
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))


@dataclass
class AtmosphereNormalizer:
    """Normalize 70 atmosphere channels, applying log1p only to total precipitation."""

    mean: torch.Tensor | Sequence[float]
    scale: torch.Tensor | Sequence[float]
    channels: tuple[str, ...]
    tp_channel: str = "tp"

    def __post_init__(self) -> None:
        if len(self.channels) != 70:
            raise ValueError("atmosphere normalizer expects exactly 70 channels")
        if len(self.mean) != 70 or len(self.scale) != 70:
            raise ValueError("atmosphere statistics must contain 70 values")
        if any(float(value) <= 0 for value in self.scale):
            raise ValueError("atmosphere scale values must be positive")
        self.mean = tuple(float(value) for value in self.mean)
        self.scale = tuple(float(value) for value in self.scale)

    @property
    def tp_index(self) -> int | None:
        return self.channels.index(self.tp_channel) if self.tp_channel in self.channels else None

    def normalize(self, data: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
        return self.normalize_with_mask(data, channel_dim)[0]

    def normalize_with_mask(self, data: torch.Tensor, channel_dim: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        finite = torch.isfinite(data)
        safe = data
        index = self.tp_index
        if index is not None:
            dim = channel_dim if channel_dim >= 0 else data.ndim + channel_dim
            tp = safe.select(dim, index).clamp_min(0).to(torch.float64)
            tp = torch.log(tp + 1.0).to(data.dtype)
            safe = safe.clone()
            safe.select(dim, index).copy_(tp)
        result = (safe - _broadcast_stats(_stats_tensor(self.mean, data), safe, channel_dim)) / _broadcast_stats(
            _stats_tensor(self.scale, data), safe, channel_dim
        )
        result = torch.where(torch.isnan(result), torch.zeros_like(result), result)
        return result.clamp(min=-ONNX_CLIP_LIMIT, max=ONNX_CLIP_LIMIT), finite

    def denormalize(self, data: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
        dim = channel_dim if channel_dim >= 0 else data.ndim + channel_dim
        result = data * _broadcast_stats(_stats_tensor(self.scale, data), data, channel_dim) + _broadcast_stats(
            _stats_tensor(self.mean, data), data, channel_dim
        )
        if self.tp_index is not None:
            result = result.clone()
            tp = result.select(dim, self.tp_index).expm1().clamp_min(0)
            result.select(dim, self.tp_index).copy_(tp)
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))

    @classmethod
    def from_onnx(
        cls,
        path: str | Path,
        channels: Sequence[str],
        *,
        mean_name: str = "v96583",
        scale_name: str = "v96585",
    ) -> AtmosphereNormalizer:
        """Load the explicitly named 78-channel v2 graph stats, selecting atmosphere channels."""

        if len(channels) != 70:
            raise ValueError("ONNX atmosphere statistics require the 70-channel manifest")
        arrays = extract_named_initializers(path, (mean_name, scale_name))
        mean = torch.as_tensor(arrays[mean_name], dtype=torch.float32).reshape(-1)
        scale = torch.as_tensor(arrays[scale_name], dtype=torch.float32).reshape(-1)
        if mean.numel() != 78 or scale.numel() != 78:
            raise ValueError("v2 ONNX mean/std initializers must each contain 78 values")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or torch.any(scale <= 0):
            raise ValueError("v2 ONNX statistics must be finite and std must be positive")
        return cls(mean[:70].tolist(), scale[:70].tolist(), tuple(channels))

    @classmethod
    def from_netcdf(cls, mean_path: str | Path, scale_path: str | Path, channels: Sequence[str]) -> AtmosphereNormalizer:
        """Load published mean/std arrays without guessing channel order."""

        try:
            import xarray as xr
        except ImportError as exc:
            raise RuntimeError("loading NetCDF statistics requires xarray") from exc
        with xr.open_dataset(mean_path) as mean_ds, xr.open_dataset(scale_path) as scale_ds:
            mean = _read_stat_values(mean_ds, channels)
            scale = _read_stat_values(scale_ds, channels)
        return cls(mean=mean, scale=scale, channels=tuple(channels))


def _read_stat_values(dataset: object, channels: Sequence[str]) -> list[float]:
    variables = getattr(dataset, "data_vars", {})
    if len(variables) != 1:
        names = [name for name in variables if name not in {"channel", "channels"}]
        if len(names) != 1:
            raise ValueError("statistics NetCDF must contain one data variable")
        variable = variables[names[0]]
    else:
        variable = next(iter(variables.values()))

    coordinates = getattr(dataset, "coords", {})
    coordinate_name = next((name for name in ("channel", "channels") if name in coordinates), None)
    if coordinate_name is None:
        raise ValueError("statistics NetCDF must contain a channel coordinate")
    coordinate = coordinates[coordinate_name].values
    names = tuple(item.decode() if isinstance(item, bytes) else str(item) for item in coordinate.tolist())
    if len(names) != len(set(names)):
        raise ValueError("statistics channel coordinate contains duplicates")
    requested = tuple(str(item) for item in channels)
    missing = sorted(set(requested) - set(names))
    extra = sorted(set(names) - set(requested))
    if len(names) != len(requested) or missing or extra:
        detail = []
        if missing:
            detail.append(f"missing={missing}")
        if extra:
            detail.append(f"extra={extra}")
        raise ValueError("statistics channel coordinate does not match manifest: " + ", ".join(detail))
    if coordinate_name not in getattr(variable, "dims", ()):
        raise ValueError("statistics data variable is not indexed by its channel coordinate")
    try:
        # Integer selection works for both string and byte-valued NetCDF
        # coordinates while still applying the manifest-defined reorder.
        indices = [names.index(name) for name in requested]
        ordered = variable.isel({coordinate_name: indices})
    except Exception as exc:
        raise ValueError("could not reorder statistics by channel coordinate") from exc
    values = ordered.values
    if values.size != len(requested):
        raise ValueError("statistics array must contain exactly one value per channel")
    return [float(value) for value in values.reshape(-1)]


def normalize_local(data: torch.Tensor, *, channel_dim: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning normalized values and the finite-value mask."""

    return LocalNormalizer().normalize_with_mask(data, channel_dim)


def normalize_atmosphere(
    data: torch.Tensor,
    mean: Sequence[float],
    scale: Sequence[float],
    channels: Sequence[str],
    *,
    channel_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper for explicit atmosphere statistics and manifest order."""

    normalizer = AtmosphereNormalizer(mean, scale, tuple(channels))
    return normalizer.normalize_with_mask(data, channel_dim)
