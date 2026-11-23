"""Small deterministic synthetic stores used for CPU engineering validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import torch

from fjnowcast.data.schema import NowcastBatch


@dataclass
class SyntheticStore:
    """In-memory equivalent of the standard atmosphere/local/static contract."""

    time: tuple[datetime, ...]
    atmosphere: torch.Tensor
    local: torch.Tensor
    static: torch.Tensor

    def __post_init__(self) -> None:
        if self.atmosphere.ndim != 4 or self.local.ndim != 4 or self.static.ndim != 3:
            raise ValueError("synthetic arrays must be [T,C,H,W], [T,C,H,W], and [C,H,W]")
        if self.atmosphere.shape[0] != self.local.shape[0] or len(self.time) != self.local.shape[0]:
            raise ValueError("synthetic time and dynamic arrays must have matching lengths")
        if self.atmosphere.shape[1] != 70 or self.local.shape[1] != 8 or self.static.shape[0] != 2:
            raise ValueError("synthetic store channel counts must be 70, 8, and 2")
        if self.atmosphere.shape[-2:] != self.local.shape[-2:] or self.static.shape[-2:] != self.local.shape[-2:]:
            raise ValueError("synthetic arrays must share spatial dimensions")


def make_synthetic_store(
    *,
    time_steps: int = 20,
    spatial_size: int = 64,
    seed: int = 2026,
    start: datetime | None = None,
) -> SyntheticStore:
    """Create bounded fields with a deterministic precipitation signal."""

    if time_steps < 15:
        raise ValueError("at least 15 time steps are required for a 12-step training window")
    if spatial_size < 8:
        raise ValueError("spatial_size must be at least 8")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    height = width = spatial_size
    atmosphere = torch.randn((time_steps, 70, height, width), generator=generator, dtype=torch.float32)
    local = torch.randn((time_steps, 8, height, width), generator=generator, dtype=torch.float32)
    local[..., -1, :, :] = torch.rand((time_steps, height, width), generator=generator) * 100.0
    local[..., -3, :, :] = torch.rand((time_steps, height, width), generator=generator) * 25.0
    static = torch.rand((2, height, width), generator=generator)
    start_time = start or datetime(2024, 4, 1, tzinfo=timezone.utc)
    times = tuple(start_time + timedelta(hours=index) for index in range(time_steps))
    return SyntheticStore(times, atmosphere, local, static)


def _tp_bins(tp_mm: torch.Tensor) -> torch.Tensor:
    thresholds = torch.tensor((0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0), device=tp_mm.device)
    return torch.bucketize(tp_mm, thresholds).to(torch.int64)


def sample_synthetic_batch(
    store: SyntheticStore,
    *,
    batch_size: int = 1,
    window_start: int = 0,
    step: int | None = None,
    seed: int = 2026,
) -> NowcastBatch:
    """Build one teacher-forcing batch from a store without future leakage."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if step is None:
        step = deterministic_step(window_start, seed=seed)
    if not 0 <= step <= 11:
        raise ValueError("step must be in [0,11]")
    base = window_start + step
    if base + 3 >= len(store.time):
        raise IndexError("training window does not cover history and one target hour")
    history = torch.cat([store.atmosphere[base : base + 3], store.local[base : base + 3]], dim=1)
    target = store.local[base + 3].unsqueeze(0).unsqueeze(0)
    history = history.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1).contiguous()
    target = target.repeat(batch_size, 1, 1, 1, 1).contiguous()
    tp_class = _tp_bins(target[:, 0, 7])
    # Conditions describe the latest observed input frame.  The target is the
    # following hour and must not leak its calendar fields into the model.
    stamp = store.time[base + 2]
    day_of_year = min(stamp.timetuple().tm_yday, 365)
    step_tensor = torch.full((batch_size,), float(step), dtype=torch.float32)
    hour_tensor = torch.full((batch_size,), stamp.hour / 24.0, dtype=torch.float32)
    doy_tensor = torch.full((batch_size,), day_of_year / 365.0, dtype=torch.float32)
    valid_mask = torch.ones_like(target, dtype=torch.bool)
    return NowcastBatch(history, target, tp_class, step_tensor, hour_tensor, doy_tensor, valid_mask)


def deterministic_step(window_id: int, *, seed: int = 2026) -> int:
    """Return a stable pseudo-random step without mutating global RNG state."""

    generator = torch.Generator(device="cpu").manual_seed(seed + int(window_id))
    return int(torch.randint(0, 12, (1,), generator=generator).item())


make_synthetic_batch = sample_synthetic_batch
