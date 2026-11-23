"""Configuration-driven evaluation CLI for synthetic and paper metrics."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from fjnowcast.checkpoint import load_checkpoint
from fjnowcast.config import load_yaml_config
from fjnowcast.data.synthetic import make_synthetic_store
from fjnowcast.metrics import evaluate_thresholds, fractions_skill_score, radial_psd
from fjnowcast.models.config import load_model_config
from fjnowcast.models.nowcast import FuXiNowcast
from fjnowcast.rollout import rollout
from fjnowcast.training import resolve_device

try:
    from fjnowcast.onnx_tools import run_alignment
except ImportError:  # Optional alignment module/dependencies are not needed for ordinary evaluation.
    run_alignment = None

_LOCAL_CHANNELS = {"ws": 4, "gs": 5, "cr": 6, "tp": 7}
_THRESHOLD_VARIABLES = ("cr", "gs", "tp")


def _default_config() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / "configs" / "eval" / "paper.yaml"
    if not path.is_file():
        raise RuntimeError("an evaluation config is required when configs/eval/paper.yaml is unavailable")
    return load_yaml_config(path)


def _metric_settings(config: Mapping[str, Any]) -> tuple[dict[str, tuple[float, ...]], tuple[int, ...], dict[str, float]]:
    raw_thresholds = config.get("thresholds")
    if not isinstance(raw_thresholds, Mapping):
        raise ValueError("evaluation config must define thresholds as a mapping")
    thresholds: dict[str, tuple[float, ...]] = {}
    for name in _THRESHOLD_VARIABLES:
        values = raw_thresholds.get(name, raw_thresholds.get(name.upper()))
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"thresholds.{name} must be a non-empty sequence")
        converted = tuple(float(value) for value in values)
        if not converted:
            raise ValueError(f"thresholds.{name} must be a non-empty sequence")
        thresholds[name] = converted

    raw_windows = config.get("fss_windows")
    if not isinstance(raw_windows, Sequence) or isinstance(raw_windows, (str, bytes)):
        raise ValueError("fss_windows must be a sequence of positive odd integers")
    windows = tuple(int(window) for window in raw_windows)
    if not windows or any(window <= 0 or window % 2 == 0 for window in windows):
        raise ValueError("fss_windows must contain positive odd integers")

    raw_fss_thresholds = config.get("fss_thresholds", {})
    if not isinstance(raw_fss_thresholds, Mapping):
        raise ValueError("fss_thresholds must be a mapping when provided")
    fss_thresholds = {
        name: float(raw_fss_thresholds.get(name, thresholds[name][0])) for name in _THRESHOLD_VARIABLES
    }
    return thresholds, windows, fss_thresholds


def _load_station_mask(path: str | Path, spatial_shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Load and validate a spatial station mask from NumPy or torch storage."""

    mask_path = Path(path)
    if not mask_path.is_file():
        raise FileNotFoundError(f"station mask does not exist: {mask_path}")
    suffix = mask_path.suffix.lower()
    if suffix == ".npy":
        try:
            import numpy as np

            value = np.load(mask_path, allow_pickle=False)
        except ImportError as exc:
            raise RuntimeError("NumPy is required to load .npy station masks") from exc
        mask = torch.as_tensor(value)
    elif suffix in {".pt", ".pth"}:
        try:
            loaded = torch.load(mask_path, map_location="cpu", weights_only=False)
        except TypeError:
            loaded = torch.load(mask_path, map_location="cpu")
        if isinstance(loaded, Mapping):
            mask_key = "mask" if "mask" in loaded else "station_mask"
            if mask_key not in loaded:
                raise ValueError("torch station mask mapping must contain a 'mask' or 'station_mask' entry")
            loaded = loaded[mask_key]
        if not isinstance(loaded, torch.Tensor):
            loaded = torch.as_tensor(loaded)
        mask = loaded
    else:
        raise ValueError("station mask must be stored as .npy, .pt, or .pth")
    if tuple(mask.shape) != spatial_shape:
        raise ValueError(f"station mask must have shape {spatial_shape}, got {tuple(mask.shape)}")
    if mask.dtype.is_floating_point and not torch.isfinite(mask).all():
        raise ValueError("station mask contains non-finite values")
    return mask.to(device=device, dtype=torch.bool)


def _configured_path(config: Mapping[str, Any], key: str) -> str | Path | None:
    paths = config.get("paths", {})
    if not isinstance(paths, Mapping):
        raise ValueError("paths must be a mapping")
    value = paths.get(key)
    if value is None:
        value = config.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, Mapping):
        value = value.get("path", value.get("file"))
        if value is None or value == "":
            return None
    return value


def _alignment_report(
    config: Mapping[str, Any],
    *,
    model: FuXiNowcast,
    model_name: str,
    device: torch.device,
    history: torch.Tensor,
    start_time: Any,
) -> dict[str, Any]:
    """Run configured ONNX alignment or return a reasoned skip report."""

    setting = config.get("onnx_alignment", "auto")
    path = (
        _configured_path(config, "onnx")
        or _configured_path(config, "onnx_path")
        or _configured_path(config, "onnx_model")
        or _configured_path(config, "onnx_alignment_path")
    )
    if isinstance(setting, Mapping):
        mode = "auto" if bool(setting.get("enabled", True)) else "off"
        mode = str(setting.get("mode", mode)).lower()
        path = setting.get("path", path)
    elif isinstance(setting, bool):
        mode = "auto" if setting else "off"
    else:
        mode = str(setting).lower()
        if mode not in {"auto", "on", "off", "none", "disabled", "false", "skip"}:
            path = setting
            mode = "auto"
    if mode in {"off", "none", "disabled", "false", "skip"}:
        return {"skipped": True, "reason": "disabled by onnx_alignment config", "mode": mode}
    if path is None:
        return {"skipped": True, "reason": "ONNX model path is not configured", "mode": mode}
    onnx_path = Path(str(path))
    if not onnx_path.is_file():
        return {
            "skipped": True,
            "reason": f"ONNX model path does not exist: {onnx_path}",
            "mode": mode,
        }
    if run_alignment is None:
        return {
            "skipped": True,
            "reason": "ONNX alignment tool is unavailable",
            "mode": mode,
        }
    condition_time = start_time
    inputs = {
        "input": history,
        "step": torch.zeros((history.shape[0],), device=device, dtype=torch.float32),
        "hour": torch.full(
            (history.shape[0],), condition_time.hour / 24.0, device=device, dtype=torch.float32
        ),
        "doy": torch.full(
            (history.shape[0],),
            min(condition_time.timetuple().tm_yday, 365) / 365.0,
            device=device,
            dtype=torch.float32,
        ),
    }
    report = run_alignment(model, onnx_path, inputs, model_name=model_name, device=device)
    report.setdefault("mode", mode)
    return report


def _is_rank_zero() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            return torch.distributed.get_rank() == 0
        except RuntimeError:
            # Some launchers expose distributed environment variables before
            # process-group initialization; fall back to the launcher rank.
            pass
    return int(os.environ.get("RANK", "0")) == 0


def _write_result(result: dict[str, Any], output_dir: str | Path | None, filename: str) -> None:
    if output_dir is None or output_dir == "" or not _is_rank_zero():
        return
    output_path = Path(str(output_dir)) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result["output_path"] = str(output_path)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_synthetic_evaluation(
    model_name: str = "tiny",
    steps: int = 1,
    device: str = "cpu",
    *,
    config: Mapping[str, Any] | None = None,
    checkpoint: str | Path | None = None,
    station_mask: torch.Tensor | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    """Run a deterministic synthetic evaluation using resolved config values."""

    if steps < 1 or steps > 12:
        raise ValueError("synthetic evaluation steps must be in [1,12]")
    resolved_config = dict(_default_config() if config is None else config)
    thresholds, fss_windows, fss_thresholds = _metric_settings(resolved_config)
    model_config = load_model_config(model_name)
    device_info = resolve_device(device, full_model=model_config.is_full)
    torch.manual_seed(2026)
    model = FuXiNowcast(model_config).to(device_info.device)
    checkpoint_path = checkpoint or _configured_path(resolved_config, "checkpoint")
    if checkpoint_path is not None:
        # load_checkpoint uses strict=True internally; an incomplete or
        # mismatched checkpoint therefore fails instead of silently evaluating
        # random parameters.
        load_checkpoint(
            checkpoint_path,
            model=model,
            map_location=device_info.device,
            restore_rng=False,
        )
    model.eval()

    store = make_synthetic_store(time_steps=max(15, steps + 3), spatial_size=model_config.input_size)
    history = torch.cat((store.atmosphere[:3], store.local[:3]), dim=1).unsqueeze(0).to(device_info.device)
    # Rollout consumes future guidance indexed from the latest history frame.
    atmosphere = store.atmosphere[3 : 3 + steps].to(device_info.device)
    result = rollout(model, history, atmosphere, start_time=store.time[2], steps=steps)
    target = store.local[3 : 3 + steps].to(device_info.device)
    prediction = result.predictions
    if station_mask is None:
        # Synthetic data has no station catalogue; use an explicit all-true
        # mask and pass it to GS metrics through the same parameter as real data.
        station_mask = torch.ones(prediction.shape[-2:], dtype=torch.bool, device=device_info.device)
    else:
        if tuple(station_mask.shape) != tuple(prediction.shape[-2:]):
            raise ValueError(
                f"station mask must have shape {tuple(prediction.shape[-2:])}, got {tuple(station_mask.shape)}"
            )
        station_mask = station_mask.to(device=device_info.device, dtype=torch.bool)

    metric_result: dict[str, object] = {}
    for name in _THRESHOLD_VARIABLES:
        channel = _LOCAL_CHANNELS[name]
        predicted = prediction[:, :, channel]
        observed = target[:, channel].unsqueeze(0)
        metric_station_mask = station_mask if name == "gs" else None
        valid_mask = torch.ones_like(observed, dtype=torch.bool)
        metric_result[name] = {
            str(threshold): evaluate_thresholds(
                predicted,
                observed,
                (threshold,),
                station_mask=metric_station_mask,
                valid_mask=valid_mask,
            )[float(threshold)]
            for threshold in thresholds[name]
        }
        metric_result[f"{name}_fss"] = {
            str(window): fractions_skill_score(
                predicted,
                observed,
                fss_thresholds[name],
                window,
                station_mask=metric_station_mask,
                valid_mask=valid_mask,
            )
            for window in fss_windows
        }

    psd_settings = resolved_config.get("psd", {})
    psd_disabled = psd_settings is False or (
        isinstance(psd_settings, Mapping) and not bool(psd_settings.get("enabled", True))
    )
    if psd_disabled:
        metric_result["psd"] = {"skipped": True, "reason": "disabled by psd config"}
        metric_result["psd_finite"] = False
    else:
        if not isinstance(psd_settings, Mapping):
            raise ValueError("psd must be a mapping or false")
        psd_name = str(psd_settings.get("variable", psd_settings.get("channel", "cr"))).lower()
        if psd_name not in _LOCAL_CHANNELS:
            raise ValueError(f"psd.variable must be one of {sorted(_LOCAL_CHANNELS)}")
        psd_lead = int(psd_settings.get("lead", 0))
        if not 0 <= psd_lead < steps:
            raise ValueError("psd.lead must be inside the evaluated rollout")
        frequencies, power = radial_psd(prediction[0, psd_lead, _LOCAL_CHANNELS[psd_name]])
        metric_result["psd"] = {
            "variable": psd_name,
            "lead": psd_lead,
            "frequencies": frequencies.detach().cpu().tolist(),
            "power": power.detach().cpu().tolist(),
            "finite": bool(torch.isfinite(power).all()),
        }
        metric_result["psd_finite"] = bool(torch.isfinite(power).all())

    alignment = _alignment_report(
        resolved_config,
        model=model,
        model_name=model_name,
        device=device_info.device,
        history=history,
        start_time=store.time[2],
    )
    paths = resolved_config.get("paths", {})
    if not isinstance(paths, Mapping):
        raise ValueError("paths must be a mapping")
    resolved_output_dir = output_dir if output_dir is not None else paths.get("output_dir")
    output_filename = str(paths.get("output_filename", "evaluation.json"))
    output: dict[str, object] = {
        "steps": steps,
        "metrics": metric_result,
        "target_times": [item.isoformat() for item in result.target_times],
        "onnx_alignment": alignment,
        "metric_config": {
            "thresholds": {name: list(values) for name, values in thresholds.items()},
            "fss_windows": list(fss_windows),
            "fss_thresholds": fss_thresholds,
        },
    }
    _write_result(output, resolved_output_dir, output_filename)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--checkpoint", default=None, help="strict model checkpoint to evaluate")
    parser.add_argument("--station-mask", default=None, help=".npy/.pt spatial station mask")
    args = parser.parse_args(argv)
    config = load_yaml_config(args.config, args.override)
    initialization_interval = int(config.get("initialization_interval_hours", 3))
    if initialization_interval != 3:
        raise ValueError("evaluation currently supports initialization every 3 hours only")
    if not args.synthetic:
        raise RuntimeError(
            "real-data evaluation is unavailable: the real loader and 3-hour initialization catalogue "
            "are not implemented; pass --synthetic for engineering validation"
        )
    steps = int(args.steps if args.steps is not None else config.get("steps", 1))
    model_name = str(config.get("model", "tiny"))
    device = str(config.get("device", "cpu"))
    mask_path = args.station_mask or _configured_path(config, "station_mask")
    mask = None
    if mask_path is not None:
        model_config = load_model_config(model_name)
        mask_device = torch.device(device if device != "auto" else "cpu")
        mask = _load_station_mask(
            mask_path,
            (model_config.input_size, model_config.input_size),
            mask_device,
        )
    checkpoint_path = args.checkpoint or _configured_path(config, "checkpoint")
    result = run_synthetic_evaluation(
        model_name,
        steps,
        device,
        config=config,
        checkpoint=checkpoint_path,
        station_mask=mask,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
