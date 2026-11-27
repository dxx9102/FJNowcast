"""Official FuXi-Nowcast sample adapter and full-model rollout helpers.

The released ONNX graph accepts raw 78-channel frames and performs the
atmosphere normalization internally.  The project model intentionally keeps a
different public contract: its first 70 channels are already normalized and
its eight local channels remain physical values.  This module is the explicit
boundary between those two contracts.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fjnowcast.data.manifest import ChannelManifest
from fjnowcast.models.config import full_config
from fjnowcast.models.nowcast import FuXiNowcast
from fjnowcast.onnx_mapping import WeightImportReport, import_onnx_weights
from fjnowcast.onnx_runtime import create_onnx_cuda_session, cuda_tf32_disabled
from fjnowcast.rollout import RolloutResult, rollout

DEFAULT_SAMPLE_PATH = Path("references/FuXi_Nowcast_model/running_code/sample_data/input.nc")
DEFAULT_MEAN_PATH = Path("references/FuXi_Nowcast_model/running_code/sample_data/mean_era5.nc")
DEFAULT_STD_PATH = Path("references/FuXi_Nowcast_model/running_code/sample_data/std_era5.nc")
DEFAULT_ONNX_PATH = Path("references/FuXi_Nowcast_model/model_code/model.onnx")
DEFAULT_ARTIFACT_DIR = Path("outputs/release_sample_rollout")
RELEASE_CHANNELS = 78
ATMOSPHERE_CHANNELS = 70
LOCAL_CHANNELS = 8


def validate_release_times(values: Any) -> tuple[datetime, ...]:
    """Parse and strictly validate the official 07:00--15:00 UTC timeline."""

    parsed = tuple(
        datetime.fromisoformat(np.datetime_as_string(value, unit="s"))
        for value in values
    )
    normalized = tuple(
        value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
        for value in parsed
    )
    expected = tuple(datetime(2025, 6, 16, hour, tzinfo=timezone.utc) for hour in range(7, 16))
    if normalized != expected:
        raise ValueError(f"official sample times must be hourly UTC 2025-06-16 07:00..15:00, got {normalized}")
    return normalized


@dataclass(frozen=True)
class ReleaseSample:
    """Materialized nine-frame official sample and its grid coordinates."""

    raw: torch.Tensor
    normalized: torch.Tensor
    times: tuple[datetime, ...]
    lat: np.ndarray
    lon: np.ndarray
    channels: tuple[str, ...]

    @property
    def history(self) -> torch.Tensor:
        return self.normalized[:3].unsqueeze(0)

    @property
    def future_atmosphere(self) -> torch.Tensor:
        # Keep this CPU tensor on purpose; rollout transfers one frame per lead.
        return self.normalized[3:, :ATMOSPHERE_CHANNELS]

    @property
    def observations_cr(self) -> torch.Tensor:
        return self.raw[3:, 70 + 6]


def _load_xarray() -> Any:
    try:
        import xarray as xr
    except ImportError as exc:
        raise RuntimeError("release sample loading requires xarray and netCDF4") from exc
    return xr


def _read_stats(path: str | Path, variable: str, channels: tuple[str, ...]) -> torch.Tensor:
    xr = _load_xarray()
    with xr.open_dataset(path) as dataset:
        if variable not in dataset.data_vars:
            raise ValueError(f"statistics file {path} does not contain {variable!r}")
        if "channel" not in dataset.coords:
            raise ValueError(f"statistics file {path} must contain a channel coordinate")
        names = tuple(str(value) for value in dataset.channel.values.tolist())
        if names != channels:
            raise ValueError("statistics channel order must exactly match the official sample")
        values = np.asarray(dataset[variable].values)
    if values.shape != (RELEASE_CHANNELS,):
        raise ValueError(f"statistics variable {variable!r} must have shape [78], got {values.shape}")
    return torch.as_tensor(values, dtype=torch.float32)


def adapt_release_input(raw: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Convert raw 78-channel frames to the PyTorch model input contract.

    Only the first 70 channels are normalized.  Channel 69 is the atmospheric
    total precipitation field and follows the release graph's exact
    ``log1p(1000 * tp)`` transform.  The trailing eight channels stay physical
    because :class:`FuXiNowcast` normalizes them internally.
    """

    if raw.ndim < 3 or raw.shape[-3] != RELEASE_CHANNELS:
        raise ValueError("raw release data must have a 78-channel dimension")
    if mean.shape != (RELEASE_CHANNELS,) or std.shape != (RELEASE_CHANNELS,):
        raise ValueError("release statistics must have shape [78]")
    if torch.any(std <= 0):
        raise ValueError("release statistics standard deviations must be positive")
    mean = mean.to(device=raw.device, dtype=raw.dtype)
    std = std.to(device=raw.device, dtype=raw.dtype)
    leading = (slice(None),) * (raw.ndim - 3)
    atmosphere = raw[leading + (slice(None, ATMOSPHERE_CHANNELS), slice(None), slice(None))].clone()
    atmosphere[..., 69, :, :] = torch.log1p(atmosphere[..., 69, :, :] * 1000.0)
    stats_shape = (1,) * (raw.ndim - 3) + (ATMOSPHERE_CHANNELS, 1, 1)
    normalized = (atmosphere - mean[:ATMOSPHERE_CHANNELS].reshape(stats_shape)) / std[
        :ATMOSPHERE_CHANNELS
    ].reshape(stats_shape)
    local = raw[leading + (slice(ATMOSPHERE_CHANNELS, None), slice(None), slice(None))]
    return torch.cat((normalized, local), dim=-3)


def load_release_sample(
    sample_path: str | Path = DEFAULT_SAMPLE_PATH,
    *,
    mean_path: str | Path = DEFAULT_MEAN_PATH,
    std_path: str | Path = DEFAULT_STD_PATH,
) -> ReleaseSample:
    """Load and adapt the official nine-frame NetCDF sample."""

    xr = _load_xarray()
    with xr.open_dataset(sample_path) as dataset:
        if "data" not in dataset.data_vars:
            raise ValueError("official sample must contain the data variable")
        data = dataset["data"]
        expected_dims = ("time", "channel", "lat", "lon")
        if tuple(data.dims) != expected_dims or data.shape != (9, 78, 768, 768):
            raise ValueError(f"official sample data must have shape (9,78,768,768), got {data.shape}")
        channels = tuple(str(value) for value in dataset.channel.values.tolist())
        if len(channels) != RELEASE_CHANNELS:
            raise ValueError("official sample must contain exactly 78 channels")
        manifest_path = Path(__file__).resolve().parents[2] / "configs" / "data" / "atmosphere_manifest.json"
        if manifest_path.is_file() and channels[:ATMOSPHERE_CHANNELS] != ChannelManifest.load(manifest_path).channels:
            raise ValueError("official sample first 70 channels do not match the project manifest order")
        if tuple(channels[-LOCAL_CHANNELS:]) != ("t2m", "q2m", "u10m", "v10m", "ws", "gs", "cr", "tp"):
            raise ValueError("official sample trailing channels are not the expected local fields")
        times = validate_release_times(dataset.time.values)
        lat = np.asarray(dataset.lat.values)
        lon = np.asarray(dataset.lon.values)
        raw = torch.as_tensor(np.asarray(data.load().values), dtype=torch.float32)
    mean = _read_stats(mean_path, "mean", channels)
    std = _read_stats(std_path, "std", channels)
    normalized = adapt_release_input(raw, mean, std)
    return ReleaseSample(raw, normalized, times, lat, lon, channels)


def _cuda_ort_session(onnx_path: str | Path) -> Any:
    return create_onnx_cuda_session(onnx_path, purpose="release integration")


def _onnx_condition_feed(start_time: datetime, step: int) -> dict[str, np.ndarray]:
    condition_time = start_time + timedelta(hours=step)
    return {
        "step": np.array([float(step)], dtype=np.float32),
        "hour": np.array([condition_time.hour / 24.0], dtype=np.float32),
        "doy": np.array(
            [min(condition_time.timetuple().tm_yday, 365) / 365.0],
            dtype=np.float32,
        ),
    }


def _run_onnx_rollout_session(
    session: Any,
    raw_history: np.ndarray,
    future_atmosphere: np.ndarray,
    *,
    start_time: datetime,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run an ONNX rollout with the release graph's autoregressive state update."""

    raw_history = np.asarray(raw_history)
    future_atmosphere = np.asarray(future_atmosphere)
    if raw_history.ndim != 5 or raw_history.shape[0] != 1 or raw_history.shape[1] != 3:
        raise ValueError("raw_history must have shape [1,3,78,H,W]")
    if raw_history.shape[2] != RELEASE_CHANNELS:
        raise ValueError(f"raw_history must contain {RELEASE_CHANNELS} channels")
    spatial_shape = raw_history.shape[-2:]
    if (
        future_atmosphere.ndim != 5
        or future_atmosphere.shape[0] != 1
        or future_atmosphere.shape[2] != ATMOSPHERE_CHANNELS
        or future_atmosphere.shape[-2:] != spatial_shape
    ):
        raise ValueError("future_atmosphere must have shape [1,T,70,H,W] matching raw_history")
    if steps < 1:
        raise ValueError("steps must be positive")
    if future_atmosphere.shape[1] < steps:
        raise ValueError("future_atmosphere does not cover every requested rollout step")

    current = raw_history.copy()
    predictions = []
    first_next_history: np.ndarray | None = None
    for step in range(steps):
        feed = {"input": current, **_onnx_condition_feed(start_time, step)}
        outputs = session.run(None, feed)
        if len(outputs) != 2:
            raise RuntimeError(f"release ONNX graph must return two outputs, got {len(outputs)}")
        next_history = np.asarray(outputs[0])
        prediction = np.asarray(outputs[1])
        expected_history_shape = (1, 3, LOCAL_CHANNELS, *spatial_shape)
        expected_prediction_shape = (1, 1, LOCAL_CHANNELS, *spatial_shape)
        if next_history.shape != expected_history_shape:
            raise ValueError(
                "ONNX next history must have shape "
                f"{expected_history_shape}, got {next_history.shape}"
            )
        if prediction.shape != expected_prediction_shape:
            raise ValueError(
                "ONNX prediction must have shape "
                f"{expected_prediction_shape}, got {prediction.shape}"
            )
        if next_history.dtype != np.float32 or prediction.dtype != np.float32:
            raise TypeError("ONNX rollout outputs must use float32")
        if first_next_history is None:
            first_next_history = next_history.copy()
        predictions.append(prediction[:, 0].copy())
        if step + 1 < steps:
            output_concat = np.concatenate(
                (future_atmosphere[:, step : step + 1], prediction), axis=2
            )
            current = np.concatenate((current[:, -2:], output_concat), axis=1)

    assert first_next_history is not None
    return np.stack(predictions, axis=1), first_next_history


@dataclass(frozen=True)
class OnnxRollout:
    """Six-step ONNX predictions and the first-step rolling history output."""

    predictions: np.ndarray
    next_history: np.ndarray


def run_onnx_rollout(
    sample: ReleaseSample,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    *,
    steps: int = 6,
) -> OnnxRollout:
    """Run the official raw-input ONNX rollout and release its CUDA session."""

    if sample.raw.shape != (9, RELEASE_CHANNELS, 768, 768):
        raise ValueError("official sample raw input must have shape [9,78,768,768]")
    if steps < 1 or steps > sample.raw.shape[0] - 3:
        raise ValueError("steps must be covered by the sample's future frames")
    raw_history = sample.raw[:3].unsqueeze(0).cpu().numpy()
    future_atmosphere = sample.raw[3 : 3 + steps, :ATMOSPHERE_CHANNELS].unsqueeze(0).cpu().numpy()
    session = _cuda_ort_session(onnx_path)
    try:
        predictions, next_history = _run_onnx_rollout_session(
            session,
            raw_history,
            future_atmosphere,
            start_time=sample.times[2],
            steps=steps,
        )
        return OnnxRollout(predictions, next_history)
    finally:
        del session
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_onnx_first_step(
    raw_history: torch.Tensor,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    *,
    start_time: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one raw-input ONNX step and release its CUDA session immediately."""

    if raw_history.shape != (1, 3, RELEASE_CHANNELS, 768, 768):
        raise ValueError("raw_history must have shape [1,3,78,768,768]")
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    session = _cuda_ort_session(onnx_path)
    try:
        feed = {
            "input": raw_history.detach().cpu().numpy(),
            "step": np.zeros(1, dtype=np.float32),
            "hour": np.full(1, start_time.hour / 24.0, dtype=np.float32),
            "doy": np.full(1, min(start_time.timetuple().tm_yday, 365) / 365.0, dtype=np.float32),
        }
        outputs = session.run(None, feed)
        if len(outputs) != 2:
            raise RuntimeError(f"release ONNX graph must return two outputs, got {len(outputs)}")
        return np.asarray(outputs[0]).copy(), np.asarray(outputs[1]).copy()
    finally:
        del session
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass(frozen=True)
class ReleaseRollout:
    model: FuXiNowcast
    result: RolloutResult
    mapping: WeightImportReport
    onnx_predictions: np.ndarray
    onnx_next_history: np.ndarray
    onnx_prediction: np.ndarray


def run_release_rollout(
    sample: ReleaseSample,
    *,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    device: torch.device | str = "cuda",
) -> ReleaseRollout:
    """Run the six-step ONNX rollout, then execute the matching PyTorch rollout."""

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("release integration requires a CUDA-enabled PyTorch device")
    with cuda_tf32_disabled():
        onnx_rollout = run_onnx_rollout(sample, onnx_path, steps=6)
        model = FuXiNowcast(full_config()).eval()
        mapping = import_onnx_weights(model, onnx_path, strict=True)
        model.to(device)
        result = rollout(
            model,
            sample.history.to(device),
            sample.future_atmosphere,
            start_time=sample.times[2],
            steps=6,
        )
        return ReleaseRollout(
            model=model,
            result=result,
            mapping=mapping,
            onnx_predictions=onnx_rollout.predictions,
            onnx_next_history=onnx_rollout.next_history,
            onnx_prediction=onnx_rollout.predictions[:, 0:1],
        )


__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_MEAN_PATH",
    "DEFAULT_ONNX_PATH",
    "DEFAULT_SAMPLE_PATH",
    "DEFAULT_STD_PATH",
    "OnnxRollout",
    "ReleaseRollout",
    "ReleaseSample",
    "adapt_release_input",
    "load_release_sample",
    "normalize_release_input",
    "normalize_release_sample",
    "run_onnx_first_step",
    "run_onnx_rollout",
    "run_release_rollout",
    "validate_release_times",
]

# Descriptive compatibility aliases for callers that name this boundary
# explicitly as normalization rather than adaptation.
normalize_release_input = adapt_release_input
normalize_release_sample = adapt_release_input
