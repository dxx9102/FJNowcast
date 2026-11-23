"""Validation for the standard atmosphere/local/static store contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import torch

from fjnowcast.data.manifest import LOCAL_CHANNELS, ChannelManifest

REQUIRED_METADATA = (
    "source",
    "units",
    "interpolation_method",
    "time_range",
    "spatial_range",
    "conversion_version",
)


@dataclass
class StandardStore:
    """Validated arrays and provenance for one standard data store."""

    atmosphere: torch.Tensor
    local: torch.Tensor
    static: torch.Tensor
    time: tuple[datetime, ...]
    atmosphere_channels: tuple[str, ...]
    local_channels: tuple[str, ...]
    lat: tuple[float, ...]
    lon: tuple[float, ...]
    metadata: Mapping[str, Any]

    def validate(self, manifest: ChannelManifest, *, height: int | None = None, width: int | None = None) -> None:
        validate_standard_store(
            self.atmosphere,
            self.local,
            self.static,
            self.time,
            self.atmosphere_channels,
            self.local_channels,
            self.lat,
            self.lon,
            self.metadata,
            manifest=manifest,
            height=height,
            width=width,
        )


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return result.astimezone(timezone.utc)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("time coordinate contains NaT")
        seconds = value.astype("datetime64[s]").astype("int64")
        return datetime.fromtimestamp(int(seconds), tz=timezone.utc)
    if isinstance(value, str):
        try:
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid UTC time value: {value!r}") from exc
        return (result if result.tzinfo is not None else result.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    raise TypeError(f"unsupported time value: {value!r}")


def _validate_times(values: Sequence[Any]) -> tuple[datetime, ...]:
    try:
        times = tuple(_as_utc(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("time coordinate must contain valid UTC timestamps") from exc
    if not times:
        raise ValueError("time coordinate cannot be empty")
    if any(value.minute or value.second or value.microsecond for value in times):
        raise ValueError("time coordinate must be aligned to UTC whole hours")
    for previous, current in zip(times, times[1:]):
        if current <= previous or current - previous != timedelta(hours=1):
            raise ValueError("time coordinate must be strictly increasing UTC hourly values")
    return times


def validate_standard_store(
    atmosphere: torch.Tensor,
    local: torch.Tensor,
    static: torch.Tensor,
    time: Sequence[Any],
    atmosphere_channels: Sequence[str],
    local_channels: Sequence[str] = LOCAL_CHANNELS,
    lat: Sequence[float] | None = None,
    lon: Sequence[float] | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    manifest: ChannelManifest,
    height: int | None = None,
    width: int | None = None,
) -> tuple[datetime, ...]:
    """Validate dimensions, coordinates, channel names, time and provenance metadata."""

    if atmosphere.ndim != 4 or local.ndim != 4 or static.ndim != 3:
        raise ValueError("standard arrays must be [time,channel,lat,lon], [time,channel,lat,lon], [channel,lat,lon]")
    if atmosphere.shape[1] != 70 or local.shape[1] != 8 or static.shape[0] != 2:
        raise ValueError("standard arrays require 70 atmosphere, 8 local, and 2 static channels")
    if atmosphere.shape[0] != local.shape[0] or atmosphere.shape[-2:] != local.shape[-2:]:
        raise ValueError("dynamic arrays must share time and spatial dimensions")
    if static.shape[-2:] != atmosphere.shape[-2:]:
        raise ValueError("static and dynamic arrays must share spatial dimensions")
    actual_height, actual_width = map(int, atmosphere.shape[-2:])
    if (height is not None and actual_height != height) or (width is not None and actual_width != width):
        raise ValueError("store spatial dimensions do not match the configured grid")
    times = _validate_times(time)
    if len(times) != atmosphere.shape[0]:
        raise ValueError("time coordinate length does not match dynamic arrays")
    if tuple(local_channels) != LOCAL_CHANNELS:
        raise ValueError(f"local channels must be exactly {LOCAL_CHANNELS}")
    manifest.validate_source(tuple(atmosphere_channels) + tuple(local_channels))
    if lat is None or lon is None or len(lat) != actual_height or len(lon) != actual_width:
        raise ValueError("lat/lon coordinates must match the spatial dimensions")
    try:
        lat_values = tuple(float(value) for value in lat)
        lon_values = tuple(float(value) for value in lon)
    except (TypeError, ValueError) as exc:
        raise ValueError("lat/lon coordinates must contain numeric values") from exc
    if not all(torch.isfinite(torch.tensor(value)) for value in (*lat_values, *lon_values)):
        raise ValueError("lat/lon coordinates must be finite")
    for name, values in (("lat", lat_values), ("lon", lon_values)):
        if len(values) > 1:
            differences = tuple(right - left for left, right in zip(values, values[1:]))
            if not (all(value > 0 for value in differences) or all(value < 0 for value in differences)):
                raise ValueError(f"{name} coordinates must be strictly monotonic")
    metadata = metadata or {}
    missing = [name for name in REQUIRED_METADATA if name not in metadata]
    if missing:
        raise ValueError(f"store metadata is missing required fields: {missing}")
    if any(metadata[name] is None for name in REQUIRED_METADATA):
        raise ValueError("store metadata fields cannot be null")
    return times


def __getattr__(name: str) -> Any:
    """Expose the lazy Zarr implementation from the historical store module."""

    if name in {
        "StandardZarrStore",
        "StandardZarrLoader",
        "ZarrStore",
        "ZarrNowcastDataset",
        "ZarrDataset",
        "ZarrWindowDataset",
        "WindowedZarrDataset",
        "load_zarr",
        "load_standard_zarr",
        "open_standard_zarr",
    }:
        from fjnowcast.data import zarr

        return getattr(zarr, name)
    raise AttributeError(name)
