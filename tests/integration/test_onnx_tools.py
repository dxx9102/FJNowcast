import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from fjnowcast.data.static import extract_static_fields
from fjnowcast.models import FuXiNowcast, tiny_config
from fjnowcast.onnx_mapping import MappingSpec, import_onnx_weights
from fjnowcast.onnx_stream import inspect_onnx as stream_inspect_onnx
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
