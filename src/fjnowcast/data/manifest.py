"""Channel manifests and strict source-channel validation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

LOCAL_CHANNELS: tuple[str, ...] = ("t2m", "q2m", "u10m", "v10m", "ws", "gs", "cr", "tp")


def _normalise_names(names: Sequence[Any], *, unique: bool = True) -> tuple[str, ...]:
    result = tuple(item.decode() if isinstance(item, bytes) else str(item) for item in names)
    if any(not item for item in result):
        raise ValueError("channel names must be non-empty strings")
    if unique and len(set(result)) != len(result):
        raise ValueError(f"duplicate channel names: {result}")
    return result


@dataclass(frozen=True)
class ChannelManifest:
    """Versioned atmosphere channel ordering derived from an official sample."""

    channels: tuple[str, ...]
    version: str = "1.0"
    source: str = "official sample channel coordinate"
    local_channels: tuple[str, ...] = LOCAL_CHANNELS
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        channels = _normalise_names(self.channels)
        local = _normalise_names(self.local_channels)
        if len(channels) != 70:
            raise ValueError(f"atmosphere manifest must contain 70 channels, got {len(channels)}")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "local_channels", local)

    @property
    def all_channels(self) -> tuple[str, ...]:
        return self.channels + self.local_channels

    def validate_source(self, source_channels: Sequence[Any]) -> tuple[int, ...]:
        """Return indices that reorder an exact source set into this manifest."""

        source = _normalise_names(source_channels, unique=False)
        expected = self.all_channels
        expected_counts = Counter(expected)
        actual_counts = Counter(source)
        missing = sorted((expected_counts - actual_counts).elements())
        extra = sorted((actual_counts - expected_counts).elements())
        if missing or extra:
            detail = []
            if missing:
                detail.append(f"missing={missing}")
            if extra:
                detail.append(f"extra={extra}")
            raise ValueError("channel manifest mismatch: " + ", ".join(detail))
        indices: dict[str, deque[int]] = defaultdict(deque)
        for index, name in enumerate(source):
            indices[name].append(index)
        return tuple(indices[name].popleft() for name in expected)

    def reorder(self, values: torch.Tensor, source_channels: Sequence[Any], dim: int = 1) -> torch.Tensor:
        """Reorder a tensor and drop no channels; output uses atmosphere then local order."""

        if values.ndim <= dim:
            raise ValueError("channel dimension is outside tensor rank")
        indices = self.validate_source(source_channels)
        if values.shape[dim] != len(indices):
            raise ValueError("tensor channel dimension does not match source channel list")
        index = torch.tensor(indices, dtype=torch.long, device=values.device)
        return values.index_select(dim, index)

    def reorder_atmosphere(self, values: torch.Tensor, source_channels: Sequence[Any], dim: int = 1) -> torch.Tensor:
        """Reorder a tensor containing only the 70 atmosphere channels."""

        source = _normalise_names(source_channels)
        if set(source) != set(self.channels) or len(source) != 70:
            raise ValueError("source atmosphere channels must exactly match manifest channels")
        indices = tuple(source.index(name) for name in self.channels)
        index = torch.tensor(indices, dtype=torch.long, device=values.device)
        return values.index_select(dim, index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source": self.source,
            "channels": list(self.channels),
            "removed_local_channels": list(self.local_channels),
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ChannelManifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("channel manifest JSON must contain an object")
        if data.get("template") or data.get("channels") is None:
            raise ValueError(
                "atmosphere manifest is a template; run inspect_sample_channels on the official sample "
                "and save the resulting manifest before loading data"
            )
        return cls(
            channels=tuple(data["channels"]),
            version=str(data.get("version", "1.0")),
            source=str(data.get("source", "unknown")),
            local_channels=tuple(data.get("removed_local_channels", LOCAL_CHANNELS)),
            metadata=dict(data.get("metadata", {})),
        )


def _read_channel_coordinate(sample: Any, variable: str) -> tuple[str, ...]:
    if hasattr(sample, "coords") and variable in sample.coords:
        values = sample.coords[variable].values
        return _normalise_names(values.tolist() if hasattr(values, "tolist") else values, unique=False)
    if hasattr(sample, "variables") and variable in sample.variables:
        values = sample.variables[variable][:]
        return _normalise_names(values.tolist() if hasattr(values, "tolist") else values, unique=False)
    if isinstance(sample, (list, tuple)):
        return _normalise_names(sample, unique=False)
    raise ValueError(f"could not find {variable!r} coordinate in sample")


def inspect_sample_channels(
    sample: str | Path | Any,
    *,
    variable: str = "channel",
    local_channels: Sequence[str] = LOCAL_CHANNELS,
    version: str = "1.0",
) -> ChannelManifest:
    """Read official sample NetCDF channel coordinates and build a strict manifest.

    The file is opened through xarray or netCDF4 when available and closed immediately.
    A sequence or already opened dataset is also accepted for deterministic unit tests.
    """

    opened = None
    if isinstance(sample, (str, Path)):
        path = Path(sample)
        try:
            import xarray as xr

            opened = xr.open_dataset(path)
            names = _read_channel_coordinate(opened, variable)
        except ImportError:
            try:
                import netCDF4

                opened = netCDF4.Dataset(path, mode="r")
                names = _read_channel_coordinate(opened, variable)
            except ImportError as exc:
                raise RuntimeError("inspect_sample_channels requires xarray or netCDF4") from exc
        finally:
            if opened is not None and hasattr(opened, "close"):
                opened.close()
    else:
        names = _read_channel_coordinate(sample, variable)
    local = _normalise_names(local_channels)
    if any(name not in names for name in local):
        missing = sorted(set(local) - set(names))
        raise ValueError(f"official sample is missing local channels: {missing}")
    if len(names) != 70 + len(local):
        raise ValueError(f"expected 78 sample channels, got {len(names)}")
    if names[-len(local) :] != local:
        raise ValueError("official sample must place the eight local channels after the 70 atmosphere channels")
    atmosphere = names[:70]
    return ChannelManifest(atmosphere, version=version, source=str(sample), local_channels=local)


def validate_channel_manifest(
    source_channels: Sequence[Any], manifest: ChannelManifest
) -> tuple[int, ...]:
    """Validate a source coordinate and return its strict reorder indices."""

    return manifest.validate_source(source_channels)
