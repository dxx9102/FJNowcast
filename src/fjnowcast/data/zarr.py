"""Read-only loading of the standard time-windowed Zarr data contract.

The loader deliberately keeps the Zarr arrays open and only materialises the
four dynamic frames needed by one teacher-forced sample.  Coordinates and
metadata are small, so they are validated at construction time; the years of
gridded values are never read into memory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from fjnowcast.data.manifest import LOCAL_CHANNELS, ChannelManifest
from fjnowcast.data.normalization import AtmosphereNormalizer
from fjnowcast.data.sampling import WindowSampler, select_training_step, validate_window_bounds
from fjnowcast.data.schema import NowcastBatch
from fjnowcast.data.store import REQUIRED_METADATA, _as_utc, _validate_times


def _open_zarr_group(path: str | Path | Any) -> Any:
    """Open a Zarr group in read-only mode without importing Zarr for CPU tests."""

    if not isinstance(path, (str, Path)):
        return path
    try:
        import zarr
    except ImportError as exc:
        raise RuntimeError("Zarr loading requires the optional 'zarr' dependency") from exc
    try:
        return zarr.open_group(store=str(path), mode="r")
    except TypeError:
        return zarr.open_group(str(path), mode="r")


def _attrs(value: Any) -> Mapping[str, Any]:
    attrs = getattr(value, "attrs", {})
    try:
        return dict(attrs)
    except (TypeError, ValueError):
        return {}


def _array(group: Any, *names: str) -> Any | None:
    for name in names:
        try:
            return group[name]
        except (KeyError, TypeError, AttributeError):
            continue
    return None


def _coordinate(group: Any, names: Sequence[str], *, length: int | None = None) -> tuple[Any, ...] | None:
    """Read a coordinate from common standard-Zarr locations or root attrs."""

    coords = _array(group, "coords", "coordinates")
    candidates = [group]
    if coords is not None:
        candidates.insert(0, coords)
    for owner in candidates:
        for name in names:
            values = _array(owner, name)
            if values is not None:
                raw = values[:] if hasattr(values, "__getitem__") else values
                if getattr(getattr(raw, "dtype", None), "kind", None) == "M":
                    return tuple(raw)
                try:
                    return tuple(raw.tolist() if hasattr(raw, "tolist") else raw)
                except TypeError:
                    return None
    root_attrs = _attrs(group)
    for name in names:
        if name in root_attrs:
            raw = root_attrs[name]
            if isinstance(raw, (str, bytes)):
                return (raw,)
            try:
                return tuple(raw)
            except TypeError:
                return None
    if length is not None:
        return None
    return None


def _channel_coordinate(
    group: Any, array: Any, names: Sequence[str], *, expected_length: int
) -> tuple[str, ...] | None:
    candidates = [array, group]
    coords = _array(group, "coords", "coordinates")
    if coords is not None:
        candidates.insert(0, coords)

    def normalise(raw: Any) -> tuple[str, ...] | None:
        if raw is None:
            return None
        if isinstance(raw, (str, bytes)):
            raw = (raw,)
        try:
            values = tuple(item.decode() if isinstance(item, bytes) else str(item) for item in raw)
        except TypeError:
            return None
        if len(values) == expected_length:
            return values
        # A few Zarr writers store one combined channel coordinate on the
        # root.  Split it only when the fixed local names make the operation
        # unambiguous; arbitrary extra channels still fail strict validation.
        if len(values) == 78 and tuple(values[-len(LOCAL_CHANNELS) :]) == LOCAL_CHANNELS:
            # Atmospheric variables may legitimately have names such as t2m,
            # u10m, v10m, and tp.  The merged root coordinate is positional:
            # first 70 atmosphere channels, followed by the eight local ones.
            if expected_length == 70:
                return values[:70]
            if expected_length == 8:
                return values[70:]
        return None

    for owner in candidates:
        attrs = _attrs(owner)
        for name in (*names, "channel"):
            if name in attrs:
                values = normalise(attrs[name])
                if values is not None:
                    return values
    for name in (*names, "channel"):
        values = _coordinate(group, (name,))
        if values is not None:
            normalised = normalise(values)
            if normalised is not None:
                return normalised
    return None


def _metadata(group: Any, arrays: Sequence[Any]) -> dict[str, Any]:
    root = _attrs(group)
    nested = root.get("metadata", {})
    if isinstance(nested, str):
        try:
            import json

            nested = json.loads(nested)
        except (TypeError, ValueError):
            nested = {}
    result = dict(nested) if isinstance(nested, Mapping) else {}
    result.update({key: value for key, value in root.items() if key != "metadata"})
    # Some writers put provenance on the atmosphere array.  Accept it only as
    # a supplement; conflicting root values remain authoritative.
    for array in arrays:
        for key, value in _attrs(array).items():
            result.setdefault(key, value)
    return result


def _validate_coordinates(
    values: Sequence[Any] | None,
    name: str,
    expected_length: int,
    expected_values: Sequence[float] | None = None,
) -> tuple[float, ...]:
    if values is None or len(values) != expected_length:
        raise ValueError(f"{name} coordinate must have length {expected_length}")
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} coordinate must contain numeric values") from exc
    if not all(torch.isfinite(torch.tensor(value)) for value in result):
        raise ValueError(f"{name} coordinate must contain only finite values")
    bound = 90.0 if name == "lat" else 180.0
    if any(abs(value) > bound for value in result):
        raise ValueError(f"{name} coordinate is outside its valid geographic range")
    if len(result) > 1:
        differences = [right - left for left, right in zip(result, result[1:])]
        if not (all(value > 0 for value in differences) or all(value < 0 for value in differences)):
            raise ValueError(f"{name} coordinate must be strictly monotonic")
    if expected_values is not None:
        expected = tuple(float(value) for value in expected_values)
        if len(expected) != len(result) or not torch.allclose(
            torch.tensor(result), torch.tensor(expected), rtol=0.0, atol=1.0e-6
        ):
            raise ValueError(f"{name} coordinate does not match the configured grid")
    return result


class StandardZarrStore:
    """Validated, read-only handles for one standard Zarr group."""

    def __init__(
        self,
        path: str | Path | Any,
        manifest: ChannelManifest | str | Path,
        *,
        expected_lat: Sequence[float] | None = None,
        expected_lon: Sequence[float] | None = None,
    ) -> None:
        self.path = Path(path) if isinstance(path, (str, Path)) else None
        self.group = _open_zarr_group(path)
        self.manifest = manifest if isinstance(manifest, ChannelManifest) else ChannelManifest.load(manifest)
        self.atmosphere = _array(self.group, "atmosphere")
        self.local = _array(self.group, "local")
        self.static = _array(self.group, "static")
        if any(array is None for array in (self.atmosphere, self.local, self.static)):
            raise ValueError("standard Zarr store must contain atmosphere, local, and static arrays")
        if len(self.atmosphere.shape) != 4 or len(self.local.shape) != 4 or len(self.static.shape) != 3:
            raise ValueError("standard Zarr arrays must be [time,channel,lat,lon], [time,channel,lat,lon], [channel,lat,lon]")
        if tuple(self.atmosphere.shape[1:])[:1] != (70,) or tuple(self.local.shape[1:])[:1] != (8,):
            raise ValueError("standard Zarr store requires 70 atmosphere and 8 local channels")
        if int(self.static.shape[0]) != 2:
            raise ValueError("standard Zarr store requires two static channels")
        if int(self.atmosphere.shape[0]) != int(self.local.shape[0]):
            raise ValueError("atmosphere and local time dimensions must match")
        if tuple(self.atmosphere.shape[-2:]) != tuple(self.local.shape[-2:]) or tuple(self.static.shape[-2:]) != tuple(self.local.shape[-2:]):
            raise ValueError("atmosphere, local, and static spatial dimensions must match")

        height, width = (int(value) for value in self.atmosphere.shape[-2:])
        time_values = _coordinate(self.group, ("time", "times"), length=int(self.atmosphere.shape[0]))
        if time_values is None:
            raise ValueError("standard Zarr store must contain a time coordinate")
        self.time = _validate_times(time_values)
        lat_values = _coordinate(self.group, ("lat", "latitude"), length=height)
        lon_values = _coordinate(self.group, ("lon", "longitude"), length=width)
        self.lat = _validate_coordinates(lat_values, "lat", height, expected_lat)
        self.lon = _validate_coordinates(lon_values, "lon", width, expected_lon)

        atmosphere_channels = _channel_coordinate(
            self.group,
            self.atmosphere,
            ("channels", "channel_names", "atmosphere_channels", "atmosphere_channel"),
            expected_length=70,
        )
        local_channels = _channel_coordinate(
            self.group,
            self.local,
            ("channels", "channel_names", "local_channels", "local_channel"),
            expected_length=8,
        )
        if atmosphere_channels is None:
            raise ValueError("atmosphere array must provide a channel coordinate")
        if local_channels is None:
            raise ValueError("local array must provide a channel coordinate")
        if len(atmosphere_channels) != 70:
            raise ValueError("atmosphere channel coordinate must contain 70 channels")
        if tuple(local_channels) != LOCAL_CHANNELS:
            raise ValueError(f"local channels must be exactly {LOCAL_CHANNELS}")
        manifest.validate_source(tuple(atmosphere_channels) + tuple(local_channels))
        self.atmosphere_channels = tuple(atmosphere_channels)
        self.local_channels = tuple(local_channels)
        self.metadata = _metadata(self.group, (self.atmosphere, self.local, self.static))
        missing = [name for name in REQUIRED_METADATA if name not in self.metadata]
        if missing:
            raise ValueError(f"store metadata is missing required fields: {missing}")
        if any(self.metadata[name] is None for name in REQUIRED_METADATA):
            raise ValueError("store metadata fields cannot be null")

    @property
    def time_length(self) -> int:
        return len(self.time)

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return int(self.atmosphere.shape[-2]), int(self.atmosphere.shape[-1])

    def read_dynamic(self, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read only a contiguous dynamic time slice from the underlying arrays."""

        if start < 0 or stop < start or stop > self.time_length:
            raise IndexError("dynamic read is outside the store time coordinate")
        atmosphere = torch.as_tensor(self.atmosphere[start:stop], dtype=torch.float32)
        local = torch.as_tensor(self.local[start:stop], dtype=torch.float32)
        return atmosphere, local

    def read_static(self) -> torch.Tensor:
        """Read static fields on demand; callers may cache this small array."""

        return torch.as_tensor(self.static[:], dtype=torch.float32)


ZarrStore = StandardZarrStore


def _tp_bins(tp_mm: torch.Tensor) -> torch.Tensor:
    thresholds = torch.tensor(
        (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0),
        device=tp_mm.device,
        dtype=tp_mm.dtype,
    )
    return torch.bucketize(tp_mm, thresholds).to(torch.int64)


class ZarrNowcastDataset(Dataset[NowcastBatch]):
    """Lazy teacher-forcing windows over a :class:`StandardZarrStore`."""

    def __init__(
        self,
        store: StandardZarrStore | str | Path | Any,
        *,
        manifest: ChannelManifest | str | Path | None = None,
        atmosphere_normalizer: AtmosphereNormalizer | None = None,
        seed: int = 2026,
        window_starts: Sequence[int] | None = None,
        expected_lat: Sequence[float] | None = None,
        expected_lon: Sequence[float] | None = None,
    ) -> None:
        if isinstance(store, StandardZarrStore):
            self.store = store
        else:
            if manifest is None:
                raise ValueError("manifest is required when opening a Zarr path")
            self.store = StandardZarrStore(
                store, manifest, expected_lat=expected_lat, expected_lon=expected_lon
            )
        self.manifest = self.store.manifest
        self.atmosphere_normalizer = atmosphere_normalizer
        if atmosphere_normalizer is None:
            raise ValueError("an AtmosphereNormalizer with explicit statistics is required")
        if tuple(atmosphere_normalizer.channels) != tuple(self.manifest.channels):
            raise ValueError("atmosphere normalizer channels must match the channel manifest")
        self.seed = int(seed)
        validate_window_bounds(self.store.time_length, 0)
        max_start = self.store.time_length - 15
        starts = tuple(range(max_start + 1)) if window_starts is None else tuple(int(value) for value in window_starts)
        if any(value < 0 or value > max_start for value in starts):
            raise IndexError("window start does not cover three history frames and all target leads")
        self.window_starts = starts
        self._static: torch.Tensor | None = None
        self._static_valid_mask: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.window_starts)

    @property
    def static(self) -> torch.Tensor:
        """Lazily materialise finite static fields for model constant injection.

        Static values are source data rather than learned parameters.  The
        loader's explicit missing-value policy is to replace non-finite source
        values with zero and retain the source-validity mask for diagnostics.
        """

        if self._static is None:
            source = self.store.read_static()
            self._static_valid_mask = torch.isfinite(source)
            self._static = torch.where(self._static_valid_mask, source, torch.zeros_like(source))
        return self._static

    @property
    def static_valid_mask(self) -> torch.Tensor:
        """Return the source finite-value mask corresponding to :attr:`static`."""

        _ = self.static
        assert self._static_valid_mask is not None
        return self._static_valid_mask

    def sample(self, window_start: int, *, window_id: int | None = None, step: int | None = None) -> NowcastBatch:
        if window_start < 0 or window_start > self.store.time_length - 15:
            raise IndexError("window start does not cover three history frames and all target leads")
        resolved_id = window_start if window_id is None else int(window_id)
        resolved_step = select_training_step(resolved_id, seed=self.seed) if step is None else int(step)
        if not 0 <= resolved_step <= 11:
            raise ValueError("step must be in [0,11]")
        base = window_start + resolved_step
        atmosphere, local = self.store.read_dynamic(base, base + 4)
        atmosphere = self.manifest.reorder_atmosphere(atmosphere, self.store.atmosphere_channels)
        atmosphere, _ = self.atmosphere_normalizer.normalize_with_mask(atmosphere, channel_dim=1)
        local_finite = torch.isfinite(local)
        local = torch.where(local_finite, local, torch.zeros_like(local))
        history = torch.cat((atmosphere[:3], local[:3]), dim=1).unsqueeze(0).contiguous()
        target = local[3].unsqueeze(0).unsqueeze(0).contiguous()
        valid_mask = local_finite[3].unsqueeze(0).unsqueeze(0).contiguous()
        tp_class = _tp_bins(target[:, 0, 7])
        stamp = _as_utc(self.store.time[base + 2])
        day_of_year = min(stamp.timetuple().tm_yday, 365)
        batch_size = 1
        step_tensor = torch.full((batch_size,), float(resolved_step), dtype=torch.float32)
        hour_tensor = torch.full((batch_size,), stamp.hour / 24.0, dtype=torch.float32)
        doy_tensor = torch.full((batch_size,), day_of_year / 365.0, dtype=torch.float32)
        return NowcastBatch(history, target, tp_class, step_tensor, hour_tensor, doy_tensor, valid_mask)

    def __getitem__(self, index: int) -> NowcastBatch:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = self.window_starts[index]
        return self.sample(start, window_id=start)


ZarrDataset = ZarrNowcastDataset
ZarrWindowDataset = ZarrNowcastDataset
WindowedZarrDataset = ZarrNowcastDataset
StandardZarrLoader = StandardZarrStore
ZarrWindowSampler = WindowSampler


def collate_nowcast_batches(samples: Sequence[NowcastBatch]) -> NowcastBatch:
    """Collate Dataset samples while retaining the validated batch contract."""

    if not samples:
        raise ValueError("cannot collate an empty batch")
    if not all(isinstance(sample, NowcastBatch) for sample in samples):
        raise TypeError("all samples must be NowcastBatch instances")
    values = {
        name: torch.cat([getattr(sample, name) for sample in samples], dim=0)
        for name in NowcastBatch.__dataclass_fields__
    }
    return NowcastBatch(**values)


def open_standard_zarr(
    path: str | Path,
    manifest: ChannelManifest | str | Path,
    *,
    expected_lat: Sequence[float] | None = None,
    expected_lon: Sequence[float] | None = None,
) -> StandardZarrStore:
    """Explicit factory used by training and tests."""

    return StandardZarrStore(path, manifest, expected_lat=expected_lat, expected_lon=expected_lon)


load_zarr = open_standard_zarr
load_standard_zarr = open_standard_zarr

