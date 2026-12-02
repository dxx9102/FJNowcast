import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from fjnowcast.data.static import extract_static_fields
from fjnowcast.models import FuXiNowcast, tiny_config
from fjnowcast.onnx_mapping import (
    MappingSpec,
    extract_preprocessing_initializers,
    generate_initializer_mapping,
    import_onnx_weights,
)
from fjnowcast.onnx_stream import (
    extract_named_initializers,
)
from fjnowcast.onnx_stream import (
    inspect_onnx as stream_inspect_onnx,
)
from fjnowcast.onnx_tools import MappingSpec as FacadeMappingSpec
from fjnowcast.onnx_tools import compare_outputs, inspect_onnx, run_alignment
from fjnowcast.onnx_tools import import_onnx_weights as facade_import_onnx_weights


def test_onnx_inspection_static_extraction_and_explicit_skip(tmp_path) -> None:
    initializer = numpy_helper.from_array(np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2), name="const")
    graph = helper.make_graph(
        [],
        "mini",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])],
        initializer=[initializer],
    )
    path = tmp_path / "mini.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)
    inspection = inspect_onnx(path)
    fields = extract_static_fields(path)
    assert inspection.opset == 13
    assert fields.metadata.initializer_name == "const"
    assert fields.land_sea_mask.shape == (2, 2)
    comparison = compare_outputs([torch.zeros(1)], [np.zeros(1, dtype=np.float32)])
    assert comparison["allclose"]
    with pytest.raises(ValueError, match="alignment inputs"):
        run_alignment(FuXiNowcast(tiny_config()), path, {}, model_name="tiny")


def test_onnx_tools_reexports_split_implementations() -> None:
    assert inspect_onnx is stream_inspect_onnx
    assert FacadeMappingSpec is MappingSpec
    assert facade_import_onnx_weights is import_onnx_weights


def test_extract_named_external_initializers_reads_only_requested_ranges(tmp_path) -> None:
    expected_weight = np.arange(24, dtype=np.float32).reshape(4, 6)
    ignored_weight = np.full((8, 9), 17, dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"])],
        "external_weights",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 6])],
        initializer=[
            numpy_helper.from_array(expected_weight, name="weight"),
            numpy_helper.from_array(ignored_weight, name="unused"),
        ],
    )
    path = tmp_path / "external.onnx"
    onnx.save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]),
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="external.data",
        size_threshold=0,
    )

    loaded = extract_named_initializers(path, ["weight"])

    np.testing.assert_array_equal(loaded["weight"], expected_weight)
    assert set(loaded) == {"weight"}


def test_static_field_extraction_reads_external_initializer_only(tmp_path) -> None:
    static = np.arange(32, dtype=np.float32).reshape(1, 2, 4, 4)
    ignored = np.ones((32, 32), dtype=np.float32)
    graph = helper.make_graph(
        [],
        "external_static",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        initializer=[
            numpy_helper.from_array(static, name="const"),
            numpy_helper.from_array(ignored, name="unrelated"),
        ],
    )
    path = tmp_path / "static.onnx"
    onnx.save_model(
        helper.make_model(graph),
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="static.data",
        size_threshold=0,
    )

    fields = extract_static_fields(path)

    np.testing.assert_array_equal(fields.continuous, static[0, 0])
    np.testing.assert_array_equal(fields.land_sea_mask, static[0, 1])


def test_explicit_transpose_mapping_loads_matmul_weight(tmp_path) -> None:
    expected = np.arange(6, dtype=np.float32).reshape(2, 3)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"])],
        "mapped_weight",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
        initializer=[numpy_helper.from_array(expected, name="weight")],
    )
    path = tmp_path / "mapped.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(2, 3, bias=False)

    report = import_onnx_weights(
        model,
        path,
        MappingSpec({"weight": "projection.weight"}, transforms={"weight": "transpose"}),
        strict=False,
    )

    assert report.mapped == {"weight": "projection.weight"}
    torch.testing.assert_close(model.projection.weight, torch.from_numpy(expected.T.copy()))


def test_v2_mapping_uses_named_graph_edges_and_covers_all_model_parameters() -> None:
    path = Path("references/FuXi_Nowcast_v2/running_data/model.onnx")
    if not path.exists():
        pytest.skip("v2 release model is not present")
    with torch.device("meta"):
        model = FuXiNowcast("full")
    spec = generate_initializer_mapping(model, path)

    assert len(spec.initializer_to_parameter) == 272
    assert len(spec.transforms) == 146
    assert spec.initializer_to_parameter["v00126"] == "decoder.layers.0.blocks.0.attn.wq.weight"
    assert spec.categories["v96583"] == "input_preprocessing_stat"
    assert spec.categories["v96585"] == "input_preprocessing_stat"


def test_extract_v2_named_preprocessing_tensors(tmp_path) -> None:
    tensors = [
        numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name)
        for name, shape in (
            ("in_mean", (1, 1, 78, 1, 1)),
            ("in_std", (1, 1, 78, 1, 1)),
            ("out_mean", (8, 1, 1)),
            ("out_std", (8, 1, 1)),
            ("static", (1, 2, 4, 4)),
        )
    ]
    tensors[1].CopyFrom(numpy_helper.from_array(np.ones((1, 1, 78, 1, 1), dtype=np.float32), name="in_std"))
    tensors[3].CopyFrom(numpy_helper.from_array(np.ones((8, 1, 1), dtype=np.float32), name="out_std"))
    graph = helper.make_graph(
        [],
        "preprocessing",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        initializer=tensors,
    )
    path = tmp_path / "preprocessing.onnx"
    onnx.save(helper.make_model(graph), path)

    arrays = extract_preprocessing_initializers(
        path,
        input_mean_name="in_mean",
        input_std_name="in_std",
        output_mean_name="out_mean",
        output_std_name="out_std",
        const_name="static",
    )

    assert arrays["input_mean"].shape == (1, 1, 78, 1, 1)
    assert arrays["mean"].shape == (8, 1, 1)
    assert arrays["const"].dtype == np.float32


def test_run_alignment_adapts_raw_input_and_requests_forecast_then_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mean = np.zeros((1, 1, 78, 1, 1), dtype=np.float32)
    std = np.ones_like(mean)
    graph = helper.make_graph(
        [],
        "release_stats",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        initializer=[
            numpy_helper.from_array(mean, name="v96583"),
            numpy_helper.from_array(std, name="v96585"),
        ],
    )
    path = tmp_path / "stats.onnx"
    onnx.save(helper.make_model(graph), path)
    observed: dict[str, object] = {}

    class FakeSession:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            observed["session"] = (model_path, providers)

        def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            observed["output_names"] = output_names
            observed["feed"] = feed
            adapted = observed["torch_input"].numpy()
            return [adapted[:, :1, 70:71], adapted[:, :, 70:78]]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=FakeSession))

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, value, step, hour, doy, *, return_aux: bool):
            observed["torch_input"] = value.detach().clone()
            observed["return_aux"] = return_aux
            return SimpleNamespace(
                prediction=value[:, :1, 70:71],
                next_history=value[:, :, 70:78],
            )

    raw = torch.full((1, 3, 78, 1, 1), 2.0)
    raw[:, :, 69] = 3.0
    raw[:, :, 77] = 5.0
    result = run_alignment(
        FakeModel(),
        path,
        {
            "input": raw,
            "step": torch.zeros(1),
            "hour": torch.zeros(1),
            "doy": torch.zeros(1),
        },
        model_name="tiny",
    )

    feed = observed["feed"]
    adapted = observed["torch_input"]
    assert observed["output_names"] == ["forecast", "history"]
    assert observed["return_aux"] is False
    np.testing.assert_array_equal(feed["input"], raw.numpy())
    assert not np.array_equal(feed["input"], adapted.numpy())
    torch.testing.assert_close(observed["torch_input"][:, :, :69], torch.full((1, 3, 69, 1, 1), 2.0))
    assert adapted[0, 0, 69, 0, 0].item() == pytest.approx(np.log1p(3.0))
    assert observed["torch_input"][0, 0, 77, 0, 0].item() == 5.0
    assert result["allclose"]
