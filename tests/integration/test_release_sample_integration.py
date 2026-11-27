"""Explicit CUDA integration against the published official sample.

This test is intentionally opt-in because it loads a multi-gigabyte sample,
the full model, and the CUDA ONNX graph.
"""

from __future__ import annotations

import importlib.util
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

from fjnowcast.plotting import save_cr_comparison_plot
from fjnowcast.release_sample import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_MEAN_PATH,
    DEFAULT_ONNX_PATH,
    DEFAULT_SAMPLE_PATH,
    DEFAULT_STD_PATH,
    load_release_sample,
    run_release_rollout,
)


@pytest.mark.release_integration
@pytest.mark.skipif(
    os.environ.get("FJNOWCAST_RUN_RELEASE_INTEGRATION") != "1",
    reason="set FJNOWCAST_RUN_RELEASE_INTEGRATION=1 to run the CUDA release integration",
)
def test_official_release_sample_full_rollout_and_plot() -> None:
    required = {
        "sample": DEFAULT_SAMPLE_PATH,
        "mean": DEFAULT_MEAN_PATH,
        "std": DEFAULT_STD_PATH,
        "onnx": DEFAULT_ONNX_PATH,
    }
    missing = [f"{name}={path}" for name, path in required.items() if not Path(path).is_file()]
    if missing:
        pytest.fail("release integration reference files are missing: " + ", ".join(missing))
    if not torch.cuda.is_available():
        pytest.fail("release integration requires torch.cuda.is_available()")
    for package in ("xarray", "netCDF4", "matplotlib", "onnxruntime"):
        if importlib.util.find_spec(package) is None:
            pytest.fail(f"release integration requires the optional package {package}")

    sample = load_release_sample()
    rollout = run_release_rollout(sample)
    assert rollout.result.predictions.shape == (1, 6, 8, 768, 768)
    assert torch.isfinite(rollout.result.predictions).all()
    assert rollout.onnx_predictions.shape == (1, 6, 8, 768, 768)
    assert np.isfinite(rollout.onnx_predictions).all()
    prediction = rollout.result.predictions[:, 0:1]
    reconstructed_next_history = torch.cat((sample.history[:, 1:, 70:].to(prediction.device), prediction), dim=1)
    assert np.allclose(
        reconstructed_next_history.detach().cpu().numpy(), rollout.onnx_next_history, atol=1e-4, rtol=1e-4
    )
    assert np.allclose(
        prediction.detach().cpu().numpy(), rollout.onnx_prediction, atol=1e-4, rtol=1e-4
    )
    pytorch_predictions = rollout.result.predictions.detach().cpu().numpy()
    max_abs_error = float(np.max(np.abs(pytorch_predictions - rollout.onnx_predictions)))
    mean_abs_error = float(np.mean(np.abs(pytorch_predictions - rollout.onnx_predictions)))
    np.testing.assert_allclose(
        pytorch_predictions,
        rollout.onnx_predictions,
        atol=1e-4,
        rtol=1e-4,
        err_msg=(
            "six-step PyTorch rollout differs from ONNX: "
            f"max_abs={max_abs_error:.9g}, mean_abs={mean_abs_error:.9g}"
        ),
    )
    expected_target_times = tuple(
        datetime(2025, 6, 16, hour, tzinfo=timezone.utc) for hour in range(10, 16)
    )
    assert rollout.result.target_times == expected_target_times
    assert rollout.mapping.complete
    assert len(rollout.mapping.mapped) == 311
    assert set(rollout.mapping.auxiliary_parameters) == {"tp_head.weight", "tp_head.bias"}

    artifact_dir = Path(os.environ.get("FJNOWCAST_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR))
    artifact = save_cr_comparison_plot(
        rollout.onnx_predictions[0, :, 6],
        rollout.result.predictions[0, :, 6].detach().cpu().numpy(),
        sample.lat,
        sample.lon,
        artifact_dir / "cr_onnx_vs_pytorch_t1_t6.png",
        reference_label="ONNX",
        prediction_label="PyTorch",
    )
    assert artifact.is_file()
    assert artifact.stat().st_size > 0
