"""Deterministic training-window selection and project-default filtering."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Sampler

from fjnowcast.data.synthetic import deterministic_step


@dataclass(frozen=True)
class SampleIndex:
    """A persisted list of selected IDs and the inputs that produced it."""

    sample_ids: tuple[str, ...]
    mode: str
    seed: int
    target_fraction: float
    input_manifest_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_ids": list(self.sample_ids),
            "mode": self.mode,
            "seed": self.seed,
            "target_fraction": self.target_fraction,
            "input_manifest_hash": self.input_manifest_hash,
        }

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SampleIndex:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            sample_ids=tuple(str(item) for item in data["sample_ids"]),
            mode=str(data["mode"]),
            seed=int(data["seed"]),
            target_fraction=float(data["target_fraction"]),
            input_manifest_hash=str(data["input_manifest_hash"]),
        )


def _strong_weather(window: torch.Tensor, thresholds: tuple[float, float, float, float]) -> bool:
    if window.ndim < 2 or window.shape[-3] < 8:
        raise ValueError("local windows must have a channel dimension containing eight channels")
    ws, gs, cr, tp = thresholds
    return bool(
        (window[..., 4, :, :] >= ws).any()
        or (window[..., 5, :, :] >= gs).any()
        or (window[..., 6, :, :] >= cr).any()
        or (window[..., 7, :, :] >= tp).any()
    )


def paper_like_filter(
    sample_ids: Sequence[str],
    local_windows: Sequence[torch.Tensor],
    *,
    seed: int = 2026,
    target_fraction: float = 0.737,
    thresholds: tuple[float, float, float, float] = (10.8, 10.8, 40.0, 5.0),
) -> tuple[str, ...]:
    """Keep all strong-weather windows and deterministically sample ordinary windows."""

    if len(sample_ids) != len(local_windows):
        raise ValueError("sample_ids and local_windows must have equal lengths")
    if not 0 < target_fraction <= 1:
        raise ValueError("target_fraction must be in (0,1]")
    strong = [index for index, window in enumerate(local_windows) if _strong_weather(window, thresholds)]
    ordinary = [index for index in range(len(sample_ids)) if index not in set(strong)]
    target_count = min(len(sample_ids), max(len(strong), round(len(sample_ids) * target_fraction)))
    keep_ordinary = max(0, target_count - len(strong))
    rng = random.Random(seed)
    rng.shuffle(ordinary)
    selected = sorted(strong + ordinary[:keep_ordinary])
    return tuple(str(sample_ids[index]) for index in selected)


def build_sample_index(
    sample_ids: Sequence[str],
    local_windows: Sequence[torch.Tensor] | None = None,
    *,
    mode: str = "paper_like",
    seed: int = 2026,
    target_fraction: float = 0.737,
    input_manifest: str | bytes = "",
) -> SampleIndex:
    """Create a reproducible index; ``none`` is mandatory for test sets."""

    ids = tuple(str(item) for item in sample_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("sample IDs must be unique")
    if mode not in {"none", "paper_like"}:
        raise ValueError("mode must be 'none' or 'paper_like'")
    if mode == "paper_like":
        if local_windows is None:
            raise ValueError("paper_like mode requires local_windows")
        selected = paper_like_filter(ids, local_windows, seed=seed, target_fraction=target_fraction)
    else:
        selected = ids
    payload = input_manifest.encode() if isinstance(input_manifest, str) else input_manifest
    digest = hashlib.sha256(payload).hexdigest()
    return SampleIndex(selected, mode, seed, target_fraction, digest)


def build_sample_index_from_reader(
    sample_ids: Sequence[str],
    read_window: Callable[[int], torch.Tensor | Iterable[torch.Tensor]],
    *,
    mode: str = "paper_like",
    seed: int = 2026,
    target_fraction: float = 0.737,
    input_manifest: str | bytes = "",
) -> SampleIndex:
    """Build a sample index while materialising one local window at a time.

    Real Zarr stores can contain years of 768x768 fields.  The callback keeps
    this operation bounded to one eight-channel frame (or window) in memory.
    """

    ids = tuple(str(item) for item in sample_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("sample IDs must be unique")
    if mode not in {"none", "paper_like"}:
        raise ValueError("mode must be 'none' or 'paper_like'")
    if mode == "none":
        selected = ids
    else:
        flags_list: list[bool] = []
        for index in range(len(ids)):
            value = read_window(index)
            frames = (value,) if isinstance(value, torch.Tensor) or getattr(value, "ndim", 0) >= 3 else value
            flags_list.append(
                any(_strong_weather(torch.as_tensor(frame), (10.8, 10.8, 40.0, 5.0)) for frame in frames)
            )
        selected = _select_sample_ids(ids, flags_list, seed=seed, target_fraction=target_fraction)
    payload = input_manifest.encode() if isinstance(input_manifest, str) else input_manifest
    digest = hashlib.sha256(payload).hexdigest()
    return SampleIndex(selected, mode, seed, target_fraction, digest)


def _select_sample_ids(
    ids: tuple[str, ...], strong_flags: Sequence[bool], *, seed: int, target_fraction: float
) -> tuple[str, ...]:
    if len(ids) != len(strong_flags):
        raise ValueError("sample_ids and strong_flags must have equal lengths")
    if not 0 < target_fraction <= 1:
        raise ValueError("target_fraction must be in (0,1]")
    strong = [index for index, value in enumerate(strong_flags) if value]
    ordinary = [index for index, value in enumerate(strong_flags) if not value]
    target_count = min(len(ids), max(len(strong), round(len(ids) * target_fraction)))
    rng = random.Random(seed)
    rng.shuffle(ordinary)
    return tuple(ids[index] for index in sorted(strong + ordinary[: max(0, target_count - len(strong))]))


def build_sample_index_from_flags(
    sample_ids: Sequence[str],
    strong_flags: Sequence[bool],
    *,
    mode: str = "paper_like",
    seed: int = 2026,
    target_fraction: float = 0.737,
    input_manifest: str | bytes = "",
) -> SampleIndex:
    """Build an index from one strong-weather flag per candidate window."""

    ids = tuple(str(item) for item in sample_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("sample IDs must be unique")
    if mode not in {"none", "paper_like"}:
        raise ValueError("mode must be 'none' or 'paper_like'")
    selected = ids if mode == "none" else _select_sample_ids(ids, strong_flags, seed=seed, target_fraction=target_fraction)
    payload = input_manifest.encode() if isinstance(input_manifest, str) else input_manifest
    digest = hashlib.sha256(payload).hexdigest()
    return SampleIndex(selected, mode, seed, target_fraction, digest)


def build_sample_index_from_frame_reader(
    sample_ids: Sequence[str],
    read_frame: Callable[[int], torch.Tensor],
    *,
    frame_count: int,
    window_length: int = 15,
    mode: str = "paper_like",
    seed: int = 2026,
    target_fraction: float = 0.737,
    input_manifest: str | bytes = "",
) -> SampleIndex:
    """Scan each source frame once, then derive overlapping window flags."""

    ids = tuple(str(item) for item in sample_ids)
    if frame_count < 0 or window_length < 1:
        raise ValueError("frame_count must be non-negative and window_length must be positive")
    if mode == "none":
        return build_sample_index_from_flags(
            ids,
            (),
            mode=mode,
            seed=seed,
            target_fraction=target_fraction,
            input_manifest=input_manifest,
        )
    scanned_flags = scan_frame_flags(frame_count, read_frame)
    frame_flags = tuple(scanned_flags[index] for index in range(frame_count))
    window_flags = window_flags_from_frame_flags(frame_flags, ids, window_length=window_length)
    return build_sample_index_from_flags(
        ids,
        window_flags,
        mode=mode,
        seed=seed,
        target_fraction=target_fraction,
        input_manifest=input_manifest,
    )


def frame_indices_for_rank(frame_count: int, rank: int, world_size: int) -> tuple[int, ...]:
    """Return a non-overlapping rank shard of source frame indices."""

    if frame_count < 0 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("invalid frame-count/rank/world-size combination")
    return tuple(range(rank, frame_count, world_size))


def scan_frame_flags(
    frame_count: int,
    read_frame: Callable[[int], torch.Tensor],
    indices: Sequence[int] | None = None,
) -> dict[int, bool]:
    """Read selected source frames once and retain only strong-weather flags."""

    selected = range(frame_count) if indices is None else indices
    result: dict[int, bool] = {}
    for index in selected:
        index = int(index)
        if not 0 <= index < frame_count:
            raise ValueError("frame index is outside the source time coordinate")
        result[index] = _strong_weather(torch.as_tensor(read_frame(index)), (10.8, 10.8, 40.0, 5.0))
    return result


def reassemble_frame_flags(frame_count: int, shards: Sequence[Mapping[int, bool]]) -> tuple[bool, ...]:
    """Validate and combine rank-sharded frame flags in source order."""

    flags: list[bool | None] = [None] * frame_count
    for shard in shards:
        for raw_index, flag in shard.items():
            index = int(raw_index)
            if not 0 <= index < frame_count or flags[index] is not None:
                raise ValueError("frame flag shards are incomplete or overlapping")
            flags[index] = bool(flag)
    if any(flag is None for flag in flags):
        raise ValueError("frame flag shards do not cover the source time coordinate")
    return tuple(bool(flag) for flag in flags)


def window_flags_from_frame_flags(
    frame_flags: Sequence[bool], sample_ids: Sequence[str], *, window_length: int = 15
) -> tuple[bool, ...]:
    """Reduce per-frame flags to the any-frame flag for each training window."""

    if window_length < 1:
        raise ValueError("window_length must be positive")
    return tuple(
        any(frame_flags[int(sample_id) : int(sample_id) + window_length]) for sample_id in sample_ids
    )


def select_training_step(window_id: int, *, seed: int = 2026) -> int:
    """Public alias documenting the fixed [0,11] teacher-forcing selection."""

    return deterministic_step(window_id, seed=seed)


def validate_window_bounds(time_length: int, start: int, *, steps: int = 12) -> None:
    """Validate a 12-hour window before any array reads occur."""

    if steps != 12:
        raise ValueError("training windows are defined for exactly 12 candidate steps")
    if start < 0 or start + steps + 2 >= time_length:
        raise IndexError("time window does not cover three history frames and all target leads")


class WindowSampler(Sampler[int]):
    """Deterministic, resumable sampler for Dataset window positions.

    The sampler stores the actual order rather than regenerating it from a
    random seed on resume.  This makes a checkpoint taken between micro-steps
    unambiguous, including when a filtered sample index is in use.
    """

    def __init__(
        self,
        data_source: Sequence[object] | int,
        *,
        seed: int = 2026,
        shuffle: bool = True,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        manifest_hash: str = "",
    ) -> None:
        if isinstance(data_source, int):
            length = data_source
        else:
            length = len(data_source)
        if length < 0:
            raise ValueError("sampler length must be non-negative")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        self.length = int(length)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.manifest_hash = str(manifest_hash)
        self.position = 0
        self.num_samples = (self.length + self.world_size - 1) // self.world_size
        self.total_size = self.num_samples * self.world_size
        self.indices = self._make_indices()

    def _make_indices(self) -> tuple[int, ...]:
        values = torch.arange(self.length, dtype=torch.long)
        if self.shuffle and self.length:
            generator = torch.Generator(device="cpu").manual_seed(self.seed + self.epoch)
            values = values[torch.randperm(self.length, generator=generator)]
        if self.world_size > 1:
            # Match torch DistributedSampler: pad the global permutation to a
            # multiple of world_size, then give every rank the same count.
            if self.total_size > self.length:
                padding_size = self.total_size - self.length
                repeats = (padding_size + self.length - 1) // self.length
                padding = values.repeat(repeats)[:padding_size]
                values = torch.cat((values, padding))
            values = values[self.rank : self.total_size : self.world_size]
        return tuple(int(value) for value in values.tolist())

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        while self.position < len(self.indices):
            value = self.indices[self.position]
            self.position += 1
            yield value

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.position = 0
        self.indices = self._make_indices()

    def state_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch": self.epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "num_samples": self.num_samples,
            "total_size": self.total_size,
            "position": self.position,
            "indices": list(self.indices),
            "length": self.length,
            "input_manifest_hash": self.manifest_hash,
        }

    def load_state_dict(self, state: Mapping[str, object], *, manifest_hash: str | None = None) -> None:
        expected_hash = self.manifest_hash if manifest_hash is None else str(manifest_hash)
        stored_hash = str(state.get("input_manifest_hash", ""))
        if expected_hash and stored_hash != expected_hash:
            raise ValueError("sampler manifest hash does not match the input store")
        if int(state.get("length", self.length)) != self.length:
            raise ValueError("sampler length does not match the input dataset")
        if int(state.get("rank", self.rank)) != self.rank or int(state.get("world_size", self.world_size)) != self.world_size:
            raise ValueError("sampler distributed rank/world size does not match the current job")
        indices = tuple(int(value) for value in state.get("indices", ()))
        if len(indices) != self.num_samples:
            raise ValueError("checkpoint sampler has the wrong number of samples")
        # Padding can duplicate at most one item on an individual rank.  Any
        # larger/repeated set indicates a corrupt or incompatible checkpoint.
        counts = {value: indices.count(value) for value in set(indices)}
        if (
            any(value < 0 or value >= self.length for value in indices)
            or any(count > 2 for count in counts.values())
            or len(counts) < max(0, len(indices) - 1)
        ):
            raise ValueError("checkpoint sampler indices are invalid")
        position = int(state.get("position", 0))
        if not 0 <= position <= len(indices):
            raise ValueError("checkpoint sampler position is invalid")
        self.seed = int(state.get("seed", self.seed))
        self.shuffle = bool(state.get("shuffle", self.shuffle))
        self.epoch = int(state.get("epoch", self.epoch))
        self.indices = indices
        self.position = position


TrainingWindowSampler = WindowSampler
