from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

import fjnowcast.onnx_graph as onnx_graph_module
from fjnowcast.onnx_graph import prepare_onnx_with_outputs


def _write_cast_add_model(path: Path) -> Path:
    graph = helper.make_graph(
        nodes=[
            helper.make_node("Cast", ["x"], ["intermediate"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["intermediate", "x"], ["y"]),
        ],
        name="cast_add",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 11
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _cpu_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def test_prepare_exposes_intermediate_graph_output(tmp_path: Path) -> None:
    source_path = _write_cast_add_model(tmp_path / "source.onnx")
    original_session = _cpu_session(source_path)
    values = np.array([[1.5, -2.0]], dtype=np.float32)

    with pytest.raises(ort.capi.onnxruntime_pybind11_state.InvalidArgument, match="Invalid output name"):
        original_session.run(["intermediate"], {"x": values})

    prepared_path = prepare_onnx_with_outputs(
        source_path,
        ["intermediate", "y"],
        tmp_path / "prepared.onnx",
    )
    intermediate, prediction = _cpu_session(prepared_path).run(
        ["intermediate", "y"],
        {"x": values},
    )

    np.testing.assert_array_equal(intermediate, values)
    np.testing.assert_array_equal(prediction, values + values)
    assert [output.name for output in onnx.load(str(prepared_path)).graph.output] == [
        "y",
        "intermediate",
    ]


def test_prepare_reports_missing_node_outputs(tmp_path: Path) -> None:
    source_path = _write_cast_add_model(tmp_path / "source.onnx")
    destination_path = tmp_path / "prepared.onnx"

    with pytest.raises(
        ValueError,
        match=r"absent from node outputs: 'unknown_a', 'unknown_b'",
    ):
        prepare_onnx_with_outputs(
            source_path,
            ["unknown_a", "unknown_b"],
            destination_path,
        )

    assert not destination_path.exists()


def test_prepare_rejects_duplicate_requested_names(tmp_path: Path) -> None:
    source_path = _write_cast_add_model(tmp_path / "source.onnx")

    with pytest.raises(ValueError, match="duplicate requested ONNX output names: 'intermediate'"):
        prepare_onnx_with_outputs(
            source_path,
            ["intermediate", "intermediate"],
            tmp_path / "prepared.onnx",
        )


def test_prepare_rejects_source_equal_to_destination(tmp_path: Path) -> None:
    source_path = _write_cast_add_model(tmp_path / "source.onnx")

    with pytest.raises(ValueError, match="must be different"):
        prepare_onnx_with_outputs(source_path, ["y"], source_path)


def test_prepare_does_not_duplicate_existing_output_or_mutate_source(tmp_path: Path) -> None:
    source_path = _write_cast_add_model(tmp_path / "source.onnx")
    destination_path = tmp_path / "nested" / "prepared.onnx"

    prepare_onnx_with_outputs(source_path, ["y"], destination_path)

    source_outputs = onnx.load(str(source_path)).graph.output
    prepared_outputs = onnx.load(str(destination_path)).graph.output
    assert [output.name for output in source_outputs] == ["y"]
    assert [output.name for output in prepared_outputs] == ["y"]
    assert prepared_outputs == source_outputs


def test_prepare_cleans_temporary_file_on_save_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_path = _write_cast_add_model(tmp_path / "source.onnx")
    destination_path = tmp_path / "prepared.onnx"

    def fail_save(model: onnx.ModelProto, path: str) -> None:
        Path(path).write_bytes(b"partial")
        raise RuntimeError("injected save failure")

    monkeypatch.setattr(onnx_graph_module.onnx, "save", fail_save)
    with pytest.raises(RuntimeError, match="injected save failure"):
        prepare_onnx_with_outputs(source_path, ["intermediate"], destination_path)

    assert not destination_path.exists()
    assert not list(tmp_path.glob(f".{destination_path.name}.*.tmp.onnx"))
