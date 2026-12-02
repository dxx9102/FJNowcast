"""Command-line training entry point for synthetic and standard Zarr data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from fjnowcast.checkpoint import (
    atomic_torch_save,
    load_checkpoint,
    make_checkpoint,
    restore_balanced_state,
    save_checkpoint_bundle,
)
from fjnowcast.config import load_yaml_config
from fjnowcast.data.manifest import ChannelManifest
from fjnowcast.data.normalization import AtmosphereNormalizer
from fjnowcast.data.sampling import (
    SampleIndex,
    WindowSampler,
    build_sample_index_from_flags,
    build_sample_index_from_frame_reader,
    frame_indices_for_rank,
    reassemble_frame_flags,
    scan_frame_flags,
    select_training_step,
    window_flags_from_frame_flags,
)
from fjnowcast.data.synthetic import make_synthetic_store, sample_synthetic_batch
from fjnowcast.data.zarr import StandardZarrStore, ZarrNowcastDataset, collate_nowcast_batches
from fjnowcast.losses.balanced import BalancedL1EMA
from fjnowcast.losses.composite import LossWeights, NowcastLoss
from fjnowcast.losses.perceptual import load_frozen_lpips
from fjnowcast.models.config import load_model_config
from fjnowcast.models.nowcast import FuXiNowcast
from fjnowcast.training import (
    build_optimizer,
    build_scheduler,
    choose_precision,
    init_distributed,
    make_scaler,
    resolve_device,
    train_one_micro_step,
    wrap_distributed,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loss_weights(config: Mapping[str, object]) -> LossWeights:
    values = config.get("loss", {})
    if not isinstance(values, Mapping):
        raise TypeError("loss config must be a mapping")
    return LossWeights(
        charbonnier=float(values.get("charbonnier_weight", 1.0)),
        balanced_l1=float(values.get("balanced_l1_weight", 0.2)),
        lpips=float(values.get("lpips_weight", 0.1)),
        ssim=float(values.get("ssim_weight", 0.05)),
        focal=float(values.get("focal_weight", 0.1)),
        dice=float(values.get("dice_weight", 0.1)),
    )


def _resolve_path(value: str | Path, *, config_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = (Path.cwd() / path, config_path.parent / path, Path(__file__).resolve().parents[2] / path)
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def _data_config(config: Mapping[str, object], *, config_path: Path) -> tuple[dict[str, Any], Path | None]:
    reference = config.get("data")
    if isinstance(reference, Mapping):
        return dict(reference), None
    if not isinstance(reference, (str, Path)):
        raise ValueError("real training requires a data YAML path or mapping")
    data_path = _resolve_path(reference, config_path=config_path)
    if not data_path.exists():
        raise FileNotFoundError(f"data configuration does not exist: {data_path}")
    return load_yaml_config(data_path), data_path


def _manifest_metadata(config: Mapping[str, object], *, config_path: Path) -> tuple[str, ChannelManifest, Path]:
    """Load a concrete manifest and return its hash for checkpoint validation."""

    data_config, data_path = _data_config(config, config_path=config_path)
    channels = data_config.get("channels", {})
    if not isinstance(channels, Mapping):
        raise TypeError("data.channels must be a mapping")
    manifest_reference = channels.get("atmosphere_manifest")
    if not isinstance(manifest_reference, (str, Path)):
        raise ValueError("data.channels.atmosphere_manifest is required for real training")
    base_path = data_path if data_path is not None else config_path
    manifest_path = _resolve_path(manifest_reference, config_path=base_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"channel manifest does not exist: {manifest_path}")
    raw = manifest_path.read_bytes()
    manifest = ChannelManifest.load(manifest_path)
    return hashlib.sha256(raw).hexdigest(), manifest, manifest_path


def _load_stats_file(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as values:
            return {name: values[name].tolist() for name in values.files}
    if suffix in {".json", ".yaml", ".yml"}:
        if suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        return load_yaml_config(path)
    if suffix in {".nc", ".netcdf"}:
        # NetCDF statistics are handled as a pair by _atmosphere_normalizer;
        # retaining this branch gives a clearer error for a lone file.
        raise ValueError("NetCDF statistics must be configured as atmosphere_mean and atmosphere_std paths")
    raise ValueError(f"unsupported atmosphere statistics file type: {path.suffix}")


def _stat_value(value: Any, *, name: str, config_path: Path) -> Sequence[float] | None:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        path = _resolve_path(value, config_path=config_path)
        if not path.exists():
            raise FileNotFoundError(f"atmosphere statistic file does not exist: {path}")
        loaded = _load_stats_file(path)
        if not isinstance(loaded, Mapping):
            return loaded
        aliases = (name, "std", "scale") if name in {"scale", "std"} else (name, "mean")
        for alias in aliases:
            if alias in loaded:
                return loaded[alias]
        raise ValueError(f"statistics file {path} does not contain {name}")
    return value


def _atmosphere_normalizer(
    data_config: Mapping[str, object], *, manifest: ChannelManifest, config_path: Path
) -> AtmosphereNormalizer:
    normalization = data_config.get("normalization", {})
    if not isinstance(normalization, Mapping):
        raise TypeError("data.normalization must be a mapping")
    onnx_path_value = normalization.get("onnx_path")
    if onnx_path_value is not None:
        competing = (
            "atmosphere_mean", "atmosphere_std", "atmosphere_scale", "mean", "scale", "stats", "atmosphere_stats"
        )
        configured = [key for key in competing if normalization.get(key) is not None]
        configured.extend(
            key for key in ("stats", "atmosphere_stats")
            if data_config.get(key) is not None
        )
        if configured:
            raise ValueError(
                "normalization.onnx_path is mutually exclusive with explicit atmosphere statistics: "
                + ", ".join(configured)
            )
        return AtmosphereNormalizer.from_onnx(
            _resolve_path(onnx_path_value, config_path=config_path), manifest.channels
        )
    mean_value = normalization.get("atmosphere_mean", normalization.get("mean"))
    scale_value = normalization.get("atmosphere_std", normalization.get("atmosphere_scale", normalization.get("scale")))
    if isinstance(mean_value, (str, Path)) and isinstance(scale_value, (str, Path)):
        mean_path = _resolve_path(mean_value, config_path=config_path)
        scale_path = _resolve_path(scale_value, config_path=config_path)
        if mean_path.suffix.lower() in {".nc", ".netcdf"} and scale_path.suffix.lower() in {".nc", ".netcdf"}:
            return AtmosphereNormalizer.from_netcdf(mean_path, scale_path, manifest.channels)
    stats = normalization.get(
        "atmosphere_stats", data_config.get("atmosphere_stats", data_config.get("stats"))
    )
    if isinstance(stats, Mapping):
        mean_value = stats.get("mean", stats.get("atmosphere_mean", mean_value))
        scale_value = stats.get("scale", stats.get("std", stats.get("atmosphere_std", scale_value)))
    elif isinstance(stats, (str, Path)):
        loaded = _load_stats_file(_resolve_path(stats, config_path=config_path))
        if not isinstance(loaded, Mapping):
            raise ValueError("atmosphere_stats must contain mean and scale values")
        mean_value = loaded.get("mean", mean_value)
        scale_value = loaded.get("scale", loaded.get("std", scale_value))
    mean_value = _stat_value(mean_value, name="mean", config_path=config_path)
    scale_value = _stat_value(scale_value, name="scale", config_path=config_path)
    if mean_value is None or scale_value is None:
        raise RuntimeError(
            "real training requires explicit atmosphere mean/std statistics in data.normalization; "
            "do not silently use identity normalization"
        )
    if isinstance(mean_value, Mapping) and set(manifest.channels).issubset(mean_value):
        mean_value = [mean_value[name] for name in manifest.channels]
    if isinstance(scale_value, Mapping) and set(manifest.channels).issubset(scale_value):
        scale_value = [scale_value[name] for name in manifest.channels]
    try:
        if len(mean_value) != 70 or len(scale_value) != 70:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("atmosphere mean and scale must each contain exactly 70 values") from exc
    return AtmosphereNormalizer(mean_value, scale_value, manifest.channels)


def _configured_grid_coordinates(grid: Mapping[str, object], axis: str, length: int) -> tuple[float, ...]:
    """Expand the boundary/resolution grid contract into exact expected coordinates."""

    required = (f"{axis}_min", f"{axis}_max", f"{axis}_order", "resolution_degree")
    missing = [name for name in required if name not in grid]
    if missing:
        raise ValueError(f"data.grid is missing required fields: {missing}")
    lower = float(grid[f"{axis}_min"])
    upper = float(grid[f"{axis}_max"])
    resolution = float(grid["resolution_degree"])
    if resolution <= 0 or upper < lower:
        raise ValueError(f"data.grid {axis} bounds must be increasing with positive resolution")
    order = str(grid[f"{axis}_order"]).lower()
    if order not in {"ascending", "descending"}:
        raise ValueError(f"data.grid {axis}_order must be 'ascending' or 'descending'")
    count = (upper - lower) / resolution
    intervals = round(count)
    if intervals < 1 or abs(count - intervals) > 1.0e-5 or intervals + 1 != length:
        raise ValueError(
            f"data.grid {axis} range/resolution implies {intervals + 1} points, expected store dimension {length}"
        )
    if order == "ascending":
        return tuple(lower + index * resolution for index in range(length))
    return tuple(upper - index * resolution for index in range(length))


def _sample_source_fingerprint(
    manifest_hash: str,
    store: StandardZarrStore,
    sample_ids: Sequence[str],
) -> str:
    """Return a stable fingerprint for the source used to build a sample index."""

    payload = {
        "manifest_hash": manifest_hash,
        "sample_ids": list(sample_ids),
        "time": [value.isoformat() for value in store.time],
        "metadata": {
            name: store.metadata.get(name)
            for name in ("source", "conversion_version", "interpolation_method", "time_range", "spatial_range")
        },
        "shape": [store.time_length, *store.spatial_shape],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _sample_index_from_envelope(envelope: object) -> SampleIndex:
    """Decode a rank-zero sample-index result, including synchronized errors."""

    if not isinstance(envelope, Mapping) or not bool(envelope.get("ok", False)):
        detail = envelope.get("error", "unknown sample-index error") if isinstance(envelope, Mapping) else envelope
        raise RuntimeError(f"rank zero sample index construction failed: {detail}")
    data = envelope.get("index")
    if not isinstance(data, Mapping):
        raise RuntimeError("rank zero broadcast an invalid sample index envelope")
    return SampleIndex(
        sample_ids=tuple(str(item) for item in data["sample_ids"]),
        mode=str(data["mode"]),
        seed=int(data["seed"]),
        target_fraction=float(data["target_fraction"]),
        input_manifest_hash=str(data["input_manifest_hash"]),
    )


def aggregate_validation_metrics(values: Sequence[float | None]) -> float | None:
    """Return the mean of finite rank metrics, or ``None`` when all are invalid."""

    finite = [float(value) for value in values if value is not None and torch.isfinite(torch.tensor(value))]
    return sum(finite) / len(finite) if finite else None


def validation_metric_improved(
    validation_metric: float | None, best_metric: float | None, monitor_mode: str
) -> bool:
    """Compare metrics only on validation steps that produced a value."""

    if validation_metric is None:
        return False
    if best_metric is None:
        return True
    return validation_metric < best_metric if monitor_mode == "min" else validation_metric > best_metric


def _distributed_validation_metric(value: float | None, device: torch.device) -> float | None:
    """Aggregate the validation metric before any rank decides to checkpoint."""

    finite = value is not None and bool(torch.isfinite(torch.tensor(value)))
    reduced = torch.tensor(
        (float(value) if finite else 0.0, 1.0 if finite else 0.0),
        dtype=torch.float64,
        device=device,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
    return float(reduced[0] / reduced[1]) if float(reduced[1]) else None


def _real_data(config: Mapping[str, object], *, config_path: Path) -> tuple[ZarrNowcastDataset, WindowSampler, str, ChannelManifest]:
    data_config, data_path = _data_config(config, config_path=config_path)
    manifest_hash, manifest, _ = _manifest_metadata(config, config_path=config_path)
    base_path = data_path if data_path is not None else config_path
    paths = data_config.get("paths", {})
    if not isinstance(paths, Mapping):
        raise TypeError("data.paths must be a mapping")
    store_reference = paths.get("input_store", data_config.get("input_store"))
    if not isinstance(store_reference, (str, Path)):
        raise ValueError("data.paths.input_store is required for real training")
    store_path = _resolve_path(store_reference, config_path=base_path)
    if not store_path.exists():
        raise FileNotFoundError(f"input Zarr store does not exist: {store_path}")
    grid = data_config.get("grid", {})
    if not isinstance(grid, Mapping):
        raise TypeError("data.grid must be a mapping")
    expected_lat = _configured_grid_coordinates(grid, "lat", int(grid.get("height", 0)))
    expected_lon = _configured_grid_coordinates(grid, "lon", int(grid.get("width", 0)))
    store = StandardZarrStore(store_path, manifest, expected_lat=expected_lat, expected_lon=expected_lon)
    normalizer = _atmosphere_normalizer(data_config, manifest=manifest, config_path=base_path)
    seed = int(config.get("seed", 2026))
    dataset = ZarrNowcastDataset(store, atmosphere_normalizer=normalizer, seed=seed)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    sample_filter = data_config.get("sample_filter", {})
    if not isinstance(sample_filter, Mapping):
        raise TypeError("data.sample_filter must be a mapping")
    mode = str(sample_filter.get("mode", "none")).lower()
    filter_seed = int(sample_filter.get("seed", seed))
    target_fraction = float(sample_filter.get("target_fraction", 0.737))
    sample_ids = tuple(str(index) for index in dataset.window_starts)
    sample_id_set = set(sample_ids)
    index_path = sample_filter.get("index_path")
    if index_path is not None:
        index_file = _resolve_path(index_path, config_path=base_path)
    else:
        index_file = None
    source_fingerprint = _sample_source_fingerprint(manifest_hash, store, sample_ids)
    expected_filter_hash = hashlib.sha256(source_fingerprint.encode()).hexdigest()
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    sample_index: SampleIndex | None = None

    def validate_sample_index(loaded: SampleIndex) -> SampleIndex:
        if (
            loaded.mode != mode
            or loaded.seed != filter_seed
            or loaded.target_fraction != target_fraction
            or loaded.input_manifest_hash != expected_filter_hash
            or any(item not in sample_id_set for item in loaded.sample_ids)
            or len(set(loaded.sample_ids)) != len(loaded.sample_ids)
        ):
            raise ValueError("persisted sample index does not match the configured input store/filter")
        return loaded

    def load_or_build_sample_index() -> SampleIndex:
        if index_file is not None and index_file.is_file():
            return validate_sample_index(SampleIndex.load(index_file))

        built = build_sample_index_from_frame_reader(
            sample_ids,
            lambda index: torch.as_tensor(store.local[int(index)], dtype=torch.float32),
            frame_count=store.time_length,
            window_length=15,
            mode=mode,
            seed=filter_seed,
            target_fraction=target_fraction,
            input_manifest=source_fingerprint,
        )
        if index_file is not None:
            built.save(index_file)
        return built

    if distributed:
        cache_probe: list[object] = [None]
        if rank == 0:
            cache_probe[0] = index_file is not None and index_file.is_file()
        torch.distributed.broadcast_object_list(cache_probe, src=0)
        has_cache = bool(cache_probe[0])
        if has_cache:
            # A valid cache avoids touching the large local array on any rank.
            envelope: dict[str, object] = {"ok": False, "error": "rank zero did not load the sample index"}
            if rank == 0:
                try:
                    loaded = validate_sample_index(SampleIndex.load(index_file))  # type: ignore[arg-type]
                    envelope = {"ok": True, "index": loaded.to_dict()}
                except Exception as exc:
                    envelope = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            payload = [envelope]
            torch.distributed.broadcast_object_list(payload, src=0)
            sample_index = _sample_index_from_envelope(payload[0])
        elif mode == "none":
            # No weather scan is needed for an explicit unfiltered index, but
            # all ranks still enter the same final broadcast.
            envelope = {"ok": False, "error": "rank zero did not build a sample index"}
            if rank == 0:
                try:
                    built = build_sample_index_from_flags(
                        sample_ids,
                        (),
                        mode=mode,
                        seed=filter_seed,
                        target_fraction=target_fraction,
                        input_manifest=source_fingerprint,
                    )
                    if index_file is not None:
                        built.save(index_file)
                    envelope = {"ok": True, "index": built.to_dict()}
                except Exception as exc:
                    envelope = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            payload = [envelope]
            torch.distributed.broadcast_object_list(payload, src=0)
            sample_index = _sample_index_from_envelope(payload[0])
        else:
            local_result: dict[str, object] = {"ok": True, "flags": {}}
            try:
                local_indices = frame_indices_for_rank(store.time_length, rank, world_size)
                local_result["flags"] = scan_frame_flags(
                    store.time_length,
                    lambda index: torch.as_tensor(store.local[int(index)], dtype=torch.float32),
                    local_indices,
                )
            except Exception as exc:
                # Even a failed local read must enter all_gather_object so the
                # other ranks can leave the collective together.
                local_result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            gathered: list[object] = [None] * world_size
            torch.distributed.all_gather_object(gathered, local_result)
            envelope = {"ok": False, "error": "rank zero did not build a sample index"}
            if rank == 0:
                errors = [
                    str(item.get("error", "unknown frame-scan error"))
                    for item in gathered
                    if not isinstance(item, Mapping) or not bool(item.get("ok", False))
                ]
                if errors:
                    envelope = {"ok": False, "error": "; ".join(errors)}
                else:
                    try:
                        frame_flags = reassemble_frame_flags(
                            store.time_length,
                            [item["flags"] for item in gathered if isinstance(item, Mapping)],
                        )
                        window_flags = window_flags_from_frame_flags(frame_flags, sample_ids, window_length=15)
                        built = build_sample_index_from_flags(
                            sample_ids,
                            window_flags,
                            mode=mode,
                            seed=filter_seed,
                            target_fraction=target_fraction,
                            input_manifest=source_fingerprint,
                        )
                        if index_file is not None:
                            built.save(index_file)
                        envelope = {"ok": True, "index": built.to_dict()}
                    except Exception as exc:
                        envelope = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            payload = [envelope]
            torch.distributed.broadcast_object_list(payload, src=0)
            sample_index = _sample_index_from_envelope(payload[0])
    else:
        sample_index = load_or_build_sample_index()
    if sample_index is None:
        raise RuntimeError("sample index was not constructed")
    if (
        sample_index.mode != mode
        or sample_index.seed != filter_seed
        or sample_index.target_fraction != target_fraction
        or sample_index.input_manifest_hash != expected_filter_hash
        or any(item not in sample_id_set for item in sample_index.sample_ids)
        or len(set(sample_index.sample_ids)) != len(sample_index.sample_ids)
    ):
        raise ValueError("sample index does not match the configured input store/filter")
    dataset = ZarrNowcastDataset(
        store,
        atmosphere_normalizer=normalizer,
        seed=seed,
        window_starts=tuple(int(item) for item in sample_index.sample_ids),
    )
    sampler = WindowSampler(
        len(dataset),
        seed=int(config.get("seed", 2026)),
        rank=rank,
        world_size=world_size,
        manifest_hash=manifest_hash,
    )
    return dataset, sampler, manifest_hash, manifest


def _feature_extractor(config: Mapping[str, object], *, device: torch.device) -> torch.nn.Module | None:
    values = config.get("loss", {})
    if not isinstance(values, Mapping) or not float(values.get("lpips_weight", 0.1)):
        return None
    nested = values.get("lpips", {})
    if not isinstance(nested, Mapping):
        nested = {}
    path = values.get("lpips_weights", values.get("lpips_weight_path", nested.get("weights")))
    backend = str(values.get("lpips_backend", nested.get("backend", "lpips")))
    return load_frozen_lpips(path, backend=backend, device=device)


def _inject_real_static(model: FuXiNowcast, dataset: ZarrNowcastDataset, device: torch.device) -> None:
    """Copy the validated real-data static fields into the model's ONNX buffer."""

    static = dataset.static
    expected = (2, model.config.input_size, model.config.input_size)
    if not isinstance(static, torch.Tensor) or tuple(static.shape) != expected:
        raise ValueError(f"real-data static fields must have shape {expected}, got {tuple(static.shape)}")
    if static.dtype != torch.float32:
        raise TypeError("real-data static fields must use torch.float32")
    # ZarrNowcastDataset makes the non-finite replacement policy explicit and
    # exposes its source mask; after that policy the injected buffer must be
    # finite, otherwise model input sanitization is incomplete.
    if not torch.isfinite(static).all():
        raise ValueError("real-data static fields contain non-finite values after loader sanitization")
    valid_mask = dataset.static_valid_mask
    if tuple(valid_mask.shape) != expected or valid_mask.dtype != torch.bool:
        raise ValueError("real-data static validity mask does not match the static fields")
    with torch.no_grad():
        model.const.copy_(static.unsqueeze(0).to(device=device, dtype=model.const.dtype))


def run_training(
    config_path: str | Path,
    *,
    overrides: Sequence[str] | None = None,
    synthetic: bool = False,
    max_steps: int | None = None,
    resume: str | Path | None = None,
) -> dict[str, float]:
    """Run training with a lazy standard-Zarr path or deterministic synthetic data."""

    config_path = Path(config_path)
    config = load_yaml_config(config_path, overrides)
    model_config = load_model_config(str(config.get("model", "tiny")))
    requested_device = str(config.get("device", "auto"))
    device_info = resolve_device(requested_device, full_model=model_config.is_full)
    precision = choose_precision(str(config.get("precision", "fp32")), device_info.device)
    init_distributed(device_info.device)
    seed = int(config.get("seed", 2026))
    seed_everything(seed)
    feature_extractor = _feature_extractor(config, device=device_info.device)

    manifest_hash: str | None = None
    channel_manifest: dict[str, object] | None = None
    sampler: WindowSampler | None = None
    loader: DataLoader[Any] | None = None
    if synthetic:
        optimizer_config = config.get("optimizer", {})
        configured_steps = int(optimizer_config.get("total_steps", 1)) if isinstance(optimizer_config, Mapping) else 1
        requested_steps = int(max_steps if max_steps is not None else configured_steps)
        accumulation = int(config.get("gradient_accumulation", 1))
        store = make_synthetic_store(
            time_steps=requested_steps * max(accumulation, 1) + 16,
            spatial_size=model_config.input_size,
            seed=seed,
        )
    else:
        dataset, sampler, manifest_hash, manifest = _real_data(config, config_path=config_path)
        channel_manifest = manifest.to_dict()
        batch_size = int(config.get("batch_size", 1))
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate_nowcast_batches)

    model = FuXiNowcast(model_config).to(device_info.device)
    if not synthetic:
        assert loader is not None and dataset is not None
        _inject_real_static(model, dataset, device_info.device)
    model = wrap_distributed(model, device_info.device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = make_scaler(precision, device_info.device)
    loss_values = config.get("loss", {})
    balanced_state = BalancedL1EMA(
        momentum=float(loss_values.get("balanced_ema_momentum", 0.99)) if isinstance(loss_values, Mapping) else 0.99,
        exponent=float(loss_values.get("balanced_exponent", 0.5)) if isinstance(loss_values, Mapping) else 0.5,
    )
    criterion = NowcastLoss(
        _loss_weights(config),
        balanced_state=balanced_state,
        feature_extractor=feature_extractor,
    ).to(device_info.device)

    optimizer_config = config.get("optimizer", {})
    if not isinstance(optimizer_config, Mapping):
        raise TypeError("optimizer config must be a mapping")
    configured_steps = int(optimizer_config.get("total_steps", 1))
    steps = int(max_steps if max_steps is not None else configured_steps)
    if steps < 1:
        raise ValueError("total optimizer steps must be positive")
    accumulation = int(config.get("gradient_accumulation", 1))
    if accumulation < 1:
        raise ValueError("gradient_accumulation must be positive")

    metrics: dict[str, float] = {}
    optimizer_step = 0
    micro_step = 0
    best_metric: float | None = None
    partial_resume = False
    rank = int(os.environ.get("RANK", "0"))
    resume_path = resume if resume is not None else config.get("resume")
    data_iterator = iter(loader) if loader is not None else None
    if resume_path:
        checkpoint = load_checkpoint(
            _resolve_path(str(resume_path), config_path=config_path),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=True,
            map_location=device_info.device,
            rank=rank,
        )
        if manifest_hash is not None and checkpoint.get("manifest_hash") != manifest_hash:
            raise ValueError("checkpoint manifest hash does not match the configured input store")
        if sampler is not None:
            sampler_states = checkpoint.get("samplers")
            sampler_state = None
            if isinstance(sampler_states, Mapping):
                sampler_state = sampler_states.get(rank, sampler_states.get(str(rank)))
            if sampler_state is None:
                sampler_state = checkpoint.get("sampler")
            if sampler_state:
                sampler.load_state_dict(sampler_state, manifest_hash=manifest_hash)
            data_iterator = iter(loader)
        restore_balanced_state(criterion, checkpoint)
        optimizer_step = int(checkpoint.get("optimizer_step", 0))
        micro_step = int(checkpoint.get("micro_step", 0))
        if not 0 <= micro_step < accumulation:
            raise ValueError("checkpoint micro_step is outside gradient accumulation range")
        partial_resume = micro_step > 0
        if partial_resume and not any(parameter.grad is not None for parameter in model.parameters()):
            raise ValueError("mid-accumulation checkpoint does not contain pending gradients")
        restored_metrics = checkpoint.get("latest_metrics", checkpoint.get("metrics", {}))
        if isinstance(restored_metrics, Mapping):
            metrics = {str(name): float(value) for name, value in restored_metrics.items() if isinstance(value, (int, float))}
        restored_best = checkpoint.get("best_metric")
        best_metric = float(restored_best) if isinstance(restored_best, (int, float)) else None

    checkpoint_values = config.get("checkpoint", {})
    if not isinstance(checkpoint_values, Mapping):
        raise TypeError("checkpoint config must be a mapping")
    interval = int(checkpoint_values.get("interval_steps", 500))
    validation_interval = int(checkpoint_values.get("validation_interval", 1000))
    keep_last = int(checkpoint_values.get("keep_last", 3))
    monitor_mode = str(checkpoint_values.get("monitor_mode", "min"))
    output_dir = _resolve_path(str(checkpoint_values.get("output_dir", "outputs/checkpoints")), config_path=config_path)
    if interval < 1 or validation_interval < 1:
        raise ValueError("checkpoint intervals must be positive")
    if monitor_mode not in {"min", "max"}:
        raise ValueError("checkpoint monitor_mode must be 'min' or 'max'")

    model.train()
    if not partial_resume:
        optimizer.zero_grad(set_to_none=True)
    while optimizer_step < steps:
        values: dict[str, torch.Tensor] = {}
        while micro_step < accumulation:
            if loader is not None:
                try:
                    batch = next(data_iterator).to(device_info.device)
                except StopIteration:
                    sampler.set_epoch(sampler.epoch + 1)
                    data_iterator = iter(loader)
                    batch = next(data_iterator).to(device_info.device)
            else:
                global_window = optimizer_step * accumulation + micro_step
                batch = sample_synthetic_batch(
                    store,
                    window_start=global_window,
                    step=select_training_step(global_window, seed=seed),
                ).to(device_info.device)
            values = train_one_micro_step(
                model,
                batch,
                criterion,
                optimizer,
                scaler=scaler,
                precision=precision,
                accumulation=accumulation,
                micro_step=micro_step,
            )
            micro_step += 1
        optimizer_step += 1
        scheduler.step()
        metrics = {name: float(value.detach().cpu()) for name, value in values.items()}
        micro_step = 0

        validation_metric: float | None = None
        if optimizer_step % validation_interval == 0:
            candidate = metrics.get("total")
            validation_metric = _distributed_validation_metric(candidate, device_info.device)
            if validation_metric is not None:
                metrics["validation_metric"] = validation_metric
        is_better = validation_metric_improved(validation_metric, best_metric, monitor_mode)
        best_updated = is_better
        if best_updated:
            best_metric = validation_metric
        should_save = optimizer_step % interval == 0 or optimizer_step == steps
        if should_save or best_updated:
            if sampler is not None:
                sampler_state: dict[str, object] = sampler.state_dict()
                epoch = sampler.epoch
            else:
                window = optimizer_step * accumulation
                sampler_state = {
                    "window_start": window,
                    "window_id": window,
                    "step": select_training_step(window, seed=seed),
                    "position": window,
                }
                epoch = 0
            payload = make_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                optimizer_step=optimizer_step,
                micro_step=micro_step,
                epoch=epoch,
                sampler_state=sampler_state,
                config=config,
                balanced_state=criterion.balanced_state.state_dict(),
                metrics=metrics,
                best_metric=best_metric,
                manifest_hash=manifest_hash,
                channel_manifest=channel_manifest,
            )
            if should_save:
                save_checkpoint_bundle(
                    payload,
                    output_dir,
                    optimizer_step=optimizer_step,
                    keep_last=keep_last,
                    write_best=best_updated,
                    rank=rank,
                )
            elif best_updated:
                atomic_torch_save(payload, output_dir / "best.pt", rank=rank)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--synthetic", action="store_true", help="use deterministic synthetic data")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--resume", default=None, help="resume from a complete checkpoint")
    args = parser.parse_args(argv)
    metrics = run_training(
        args.config,
        overrides=args.override,
        synthetic=args.synthetic,
        max_steps=args.steps,
        resume=args.resume,
    )
    print({"status": "ok", "metrics": metrics})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
