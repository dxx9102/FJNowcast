import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

import fjnowcast.release_alignment as release_alignment_module
from fjnowcast.models import FuXiNowcast, tiny_config
from fjnowcast.onnx_runtime import (
    build_onnx_session_options,
    create_onnx_cuda_session,
    cuda_tf32_disabled,
    cuda_tf32_state,
    restore_cuda_tf32,
)
from fjnowcast.release_alignment import (
    AlignmentPoint,
    _capture_hooks,
    _onnx_cuda_providers,
    _onnx_cuda_session,
    _resolve_cuda_device,
    build_alignment_points,
    compare_alignment_point,
    validate_alignment_output_names,
    write_alignment_report,
)
from fjnowcast.release_sample import ReleaseSample


def test_onnx_cuda_provider_config_disables_tf32() -> None:
    providers = _onnx_cuda_providers()
    assert providers == [("CUDAExecutionProvider", {"use_tf32": "0"})]

    providers[0][1]["use_tf32"] = "1"
    assert _onnx_cuda_providers() == [("CUDAExecutionProvider", {"use_tf32": "0"})]


class _FakeSessionOptions:
    def __init__(self) -> None:
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.execution_mode = None
        self.graph_optimization_level = "default"


class _FakeExecutionMode:
    ORT_SEQUENTIAL = "sequential"


class _FakeGraphOptimizationLevel:
    ORT_DISABLE_ALL = "disabled"


class _FakeOnnxRuntime:
    SessionOptions = _FakeSessionOptions
    ExecutionMode = _FakeExecutionMode
    GraphOptimizationLevel = _FakeGraphOptimizationLevel

    class InferenceSession:
        last_kwargs = None

        def __init__(self, path: str, **kwargs) -> None:
            self.path = path
            type(self).last_kwargs = kwargs

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider"]

    @staticmethod
    def get_available_providers() -> list[str]:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_onnx_session_options_use_single_threads_and_sequential_execution() -> None:
    options = build_onnx_session_options(_FakeOnnxRuntime)
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert options.execution_mode == "sequential"
    assert options.graph_optimization_level == "default"


def test_onnx_session_options_preserve_intermediates() -> None:
    options = build_onnx_session_options(
        _FakeOnnxRuntime,
        preserve_intermediates=True,
    )
    assert options.graph_optimization_level == "disabled"


def test_onnx_cuda_session_applies_shared_precision_and_thread_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOnnxRuntime)
    onnx_path = tmp_path / "model.onnx"
    session = create_onnx_cuda_session(onnx_path, purpose="test comparison")

    kwargs = _FakeOnnxRuntime.InferenceSession.last_kwargs
    assert session.path == str(onnx_path)
    assert kwargs["providers"] == [("CUDAExecutionProvider", {"use_tf32": "0"})]
    assert kwargs["sess_options"].intra_op_num_threads == 1
    assert kwargs["sess_options"].inter_op_num_threads == 1
    assert kwargs["sess_options"].execution_mode == "sequential"
    assert kwargs["sess_options"].graph_optimization_level == "default"


def test_onnx_cuda_session_passes_through_preserve_intermediates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOnnxRuntime)
    onnx_path = tmp_path / "model.onnx"
    create_onnx_cuda_session(
        onnx_path,
        purpose="test comparison",
        preserve_intermediates=True,
    )

    kwargs = _FakeOnnxRuntime.InferenceSession.last_kwargs
    assert kwargs["sess_options"].graph_optimization_level == "disabled"


def test_alignment_session_disables_graph_optimization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOnnxRuntime)
    onnx_path = tmp_path / "model.onnx"
    session = _onnx_cuda_session(onnx_path)

    kwargs = _FakeOnnxRuntime.InferenceSession.last_kwargs
    assert session.path == str(onnx_path)
    assert kwargs["sess_options"].graph_optimization_level == "disabled"


def test_release_alignment_runs_prepared_graph_in_temporary_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_path = tmp_path / "source.onnx"
    source_path.write_bytes(b"source")
    times = tuple(
        datetime(2025, 6, 16, hour, tzinfo=timezone.utc)
        for hour in (7, 8, 9)
    )
    sample = ReleaseSample(
        raw=torch.zeros(3, 1, 1, 1),
        normalized=torch.zeros(3, 1, 1, 1),
        times=times,
        lat=np.zeros(1),
        lon=np.zeros(1),
        channels=(),
    )
    point = AlignmentPoint("intermediate", "intermediate", "intermediate")
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        release_alignment_module,
        "collect_onnx_node_outputs",
        lambda _path: frozenset({"intermediate"}),
    )

    def prepare(
        source: str | Path,
        names: list[str],
        destination: str | Path,
    ) -> Path:
        captured["source"] = Path(source)
        captured["names"] = names
        prepared = Path(destination)
        prepared.write_bytes(b"diagnostic")
        captured["prepared"] = prepared
        return prepared

    class FakeSession:
        def run(self, names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            captured["run_names"] = names
            captured["feed"] = feed
            return [np.zeros(1, dtype=np.float32)]

    def create_session(path: str | Path) -> FakeSession:
        captured["session_path"] = Path(path)
        return FakeSession()

    monkeypatch.setattr(release_alignment_module, "prepare_onnx_with_outputs", prepare)
    monkeypatch.setattr(release_alignment_module, "_onnx_cuda_session", create_session)

    values = release_alignment_module._run_onnx_intermediates(
        sample,
        [point],
        source_path,
    )

    prepared_path = captured["prepared"]
    assert isinstance(prepared_path, Path)
    assert captured["source"] == source_path
    assert captured["names"] == ["intermediate"]
    assert captured["session_path"] == prepared_path
    assert captured["run_names"] == ["intermediate"]
    assert values["intermediate"].shape == (1,)
    assert not prepared_path.exists()


def test_cuda_tf32_disabled_restores_previous_state() -> None:
    original = cuda_tf32_state()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = False
        with cuda_tf32_disabled():
            assert cuda_tf32_state() == {
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
            }
        assert cuda_tf32_state() == {
            "matmul_allow_tf32": True,
            "cudnn_allow_tf32": False,
        }
    finally:
        restore_cuda_tf32(original)


def test_alignment_point_mapping_is_complete_and_ordered() -> None:
    points = build_alignment_points()
    assert len(points) == 217
    assert len({point.name for point in points}) == 217
    assert len({point.pytorch_key for point in points}) == 217
    assert len({point.onnx_output_name for point in points}) == 217
    assert points[0].name == "normalized.last_local"
    assert points[-1].name == "next_history"
    point_names = [point.name for point in points]
    assert point_names.index("block.0.0.wv") < point_names.index("block.0.0.q_rope")
    assert point_names.index("block.0.0.q_rope") < point_names.index("block.0.0.k_rope")
    assert point_names.index("block.0.0.k_rope") < point_names.index("block.0.0.attention_context")
    required = {
        "/decoder/Add_1_output_0",
        "/decoder/ScatterND_output_0",
        "/decoder/const_embed/norm/Mul_2_output_0",
        "/decoder/layers.0/blocks.0/attn/MatMul_1_output_0",
        "/decoder/layers.0/blocks.0/attn/Reshape_5_output_0",
        "/decoder/layers.0/blocks.0/attn/Reshape_6_output_0",
        "/decoder/layers.3/blocks.5/norm2/Mul_1_output_0",
        "/decoder/Where_6_output_0",
        "/decoder/Where_12_output_0",
        "onnx::Concat_8032",
        "8051",
    }
    assert required <= {point.onnx_output_name for point in points}
    validate_alignment_output_names(points, {point.onnx_output_name for point in points})
    with pytest.raises(ValueError, match="missing 1 alignment outputs"):
        validate_alignment_output_names(points, {point.onnx_output_name for point in points[:-1]})


def test_compare_statistics_and_shape_mismatch_are_explicit() -> None:
    point = AlignmentPoint("tokens", "tokens", "/tokens")
    pytorch_values = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    onnx_values = np.array([[1.0, 2.0002, 3.01]], dtype=np.float32)
    report = compare_alignment_point(
        pytorch_values,
        onnx_values,
        point,
        atol=1e-3,
        rtol=0.0,
    )
    assert report["pytorch_shape"] == [1, 3]
    assert report["onnx_shape"] == [1, 3]
    assert report["dtype_match"] is True
    assert report["finite_ratio"] == 1.0
    assert report["max_abs_error"] == pytest.approx(0.01, abs=1e-7)
    assert report["mean_abs_error"] == pytest.approx((0.0002 + 0.01) / 3, abs=1e-7)
    assert report["rmse"] == pytest.approx(np.sqrt((0.0002**2 + 0.01**2) / 3), abs=1e-7)
    assert report["mismatch_count"] == 1
    assert report["mismatch_fraction"] == pytest.approx(1 / 3)
    assert report["cosine_similarity"] < 1.0
    assert report["allclose"] is False
    assert report["diverged"] is True

    mismatch = compare_alignment_point(
        pytorch_values,
        np.zeros((1, 4), dtype=np.float32),
        point,
    )
    assert mismatch["pytorch_shape"] == [1, 3]
    assert mismatch["onnx_shape"] == [1, 4]
    assert mismatch["max_abs_error"] is None
    assert mismatch["mismatch_fraction"] == 1.0
    assert mismatch["allclose"] is False
    assert mismatch["diverged"] is True

    mapped_point = AlignmentPoint(
        "normalized.last_local",
        "normalized.last_local",
        "/history",
        "last_local_nchw",
    )
    mapped_mismatch = compare_alignment_point(
        torch.zeros(1, 8, 2, 2),
        np.zeros((1, 3, 78, 2, 3), dtype=np.float32),
        mapped_point,
    )
    assert mapped_mismatch["onnx_shape"] == [1, 8, 2, 3]
    assert mapped_mismatch["diverged"] is True


def test_rope_qk_alignment_compares_four_dimensional_token_layout() -> None:
    points = {
        point.name: point
        for point in build_alignment_points()
        if point.name in {"block.0.0.q_rope", "block.0.0.k_rope"}
    }
    assert points["block.0.0.q_rope"].onnx_output_name.endswith("Reshape_5_output_0")
    assert points["block.0.0.k_rope"].onnx_output_name.endswith("Reshape_6_output_0")

    for name, seed in (("block.0.0.q_rope", 11), ("block.0.0.k_rope", 12)):
        torch.manual_seed(seed)
        pytorch_values = torch.randn(1, 3, 4, 32, dtype=torch.float32, device="cpu")
        onnx_values = pytorch_values.numpy().copy()
        report = compare_alignment_point(pytorch_values, onnx_values, points[name])
        assert report["pytorch_shape"] == [1, 3, 4, 32]
        assert report["onnx_shape"] == [1, 3, 4, 32]
        assert report["layout"] == "identity"
        assert report["allclose"] is True


def test_tiny_model_capture_contains_every_mapped_boundary() -> None:
    torch.manual_seed(41)
    config = tiny_config()
    model = FuXiNowcast(config).eval()
    points = build_alignment_points(
        stages=config.stages,
        blocks_per_stage=config.blocks_per_stage,
        heads=config.attention_heads,
        head_dim=config.head_dim,
    )
    captures: dict[str, torch.Tensor] = {}
    history = torch.randn(1, 3, 78, 64, 64)
    step = torch.zeros(1)
    hour = torch.zeros(1)
    doy = torch.zeros(1)
    with _capture_hooks(model, captures), torch.inference_mode():
        model(history, step, hour, doy, capture=captures)

    expected_keys = {point.pytorch_key for point in points}
    assert set(captures) == expected_keys
    assert captures["normalized.last_local"].shape == (1, 8, 64, 64)
    assert captures["tsp.output"].shape == (3, 4, 64, 64)
    assert captures["history.sanitized"].shape == (1, 3, 78, 64, 64)
    assert captures["patch.conv"].shape == (1, 128, 8, 8)
    assert captures["patch.norm"].shape == (1, 64, 128)
    assert captures["static.conv"].shape == (1, 128, 8, 8)
    assert captures["static.norm"].shape == (1, 64, 128)
    assert captures["block.0.0.wq"].shape == (1, 64, 128)
    assert captures["block.0.0.q_rope"].shape == (1, 64, 4, 32)
    assert captures["block.0.0.k_rope"].shape == (1, 64, 4, 32)
    assert captures["block.0.0.attention_context"].shape == (1, 64, 128)
    assert captures["stage.0.prediction"].shape == (1, 8, 64, 64)
    assert captures["denormalized.prediction"].shape == (1, 1, 8, 64, 64)
    assert captures["next_history"].shape == (1, 3, 8, 64, 64)


def test_report_writer_serializes_json_and_csv(tmp_path: Path) -> None:
    point = AlignmentPoint("tokens", "tokens", "/tokens")
    comparison = compare_alignment_point(
        torch.zeros(1, 2),
        np.zeros((1, 2), dtype=np.float32),
        point,
    )
    report = {
        "schema_version": 1,
        "first_divergence": None,
        "allclose": True,
        "point_count": 1,
        "tf32": {
            "cuda_available": False,
            "original": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False},
            "diagnostic": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False},
            "restored": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False},
        },
        "points": [comparison],
    }
    json_path, csv_path = write_alignment_report(report, tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["points"][0]["mismatch_count"] == 0
    assert payload["points"][0]["cosine_similarity"] == 1.0
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["point"] == "tokens"
    assert rows[0]["pytorch_shape"] == "1x2"


def test_full_alignment_rejects_cpu_before_model_construction() -> None:
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        _resolve_cuda_device("cpu")
