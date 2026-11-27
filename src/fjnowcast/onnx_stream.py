"""Streaming ONNX protobuf inspection and explicitly named array extraction.

The released model is a single approximately 2 GB protobuf.  Loading it
through ``onnx.load`` materializes every raw initializer, which is unnecessary
for an audit and can exhaust a normal CI worker.  Large files therefore use the
small wire-format reader below; it records names/shapes and seeks over raw
bytes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from fjnowcast.data.static import model_sha256


class OnnxDependencyError(RuntimeError):
    """Raised when an optional ONNX dependency is needed but unavailable."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class InitializerInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]


@dataclass
class OnnxInspection:
    sha256: str
    ir_version: int
    opset: int
    inputs: tuple[TensorInfo, ...]
    outputs: tuple[TensorInfo, ...]
    nodes: tuple[tuple[str, str], ...]
    initializers: tuple[InitializerInfo, ...]


# TensorProto enum values used by the streaming reader.  Keeping this local
# avoids importing onnx merely to name a dtype when inspecting a large file.
_TENSOR_DTYPES = {
    0: "undefined",
    1: "float",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "double",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
}


def _onnx_modules() -> tuple[Any, Any]:
    try:
        import onnx
    except ImportError as exc:
        raise OnnxDependencyError("ONNX tools require the optional onnx package") from exc
    return onnx, onnx.TensorProto


def _shape_from_value_info(value: Any) -> tuple[int | str, ...]:
    dimensions = []
    for dimension in value.type.tensor_type.shape.dim:
        if dimension.HasField("dim_value"):
            dimensions.append(int(dimension.dim_value))
        elif dimension.HasField("dim_param"):
            dimensions.append(str(dimension.dim_param))
        else:
            dimensions.append("?")
    return tuple(dimensions)


def _dtype_name(data_type: int, tensor_proto: Any | None = None) -> str:
    if tensor_proto is not None:
        try:
            return tensor_proto.DataType.Name(data_type).lower()
        except (AttributeError, ValueError):
            pass
    return _TENSOR_DTYPES.get(int(data_type), f"unknown_{data_type}")


def _read_varint(handle: BinaryIO) -> int:
    value = 0
    shift = 0
    while True:
        byte = handle.read(1)
        if not byte:
            raise EOFError("truncated protobuf varint")
        number = byte[0]
        value |= (number & 0x7F) << shift
        if number < 0x80:
            return value
        shift += 7
        if shift > 70:
            raise ValueError("protobuf varint is too long")


def _iter_wire_fields(handle: BinaryIO, end: int) -> Iterator[tuple[int, int, int, int | None]]:
    """Yield ``(field_number, wire_type, payload_offset, payload_length)``.

    Scalar varints are returned as the payload value with
    ``payload_length=None``.  Length-delimited and fixed-width fields are
    skipped before yielding, then the cursor is restored after each yield.
    """

    while handle.tell() < end:
        tag = _read_varint(handle)
        number, wire_type = tag >> 3, tag & 0x07
        if wire_type == 0:
            yield number, wire_type, _read_varint(handle), None
            continue
        if wire_type == 1:
            payload_offset, payload_length = handle.tell(), 8
        elif wire_type == 2:
            payload_length = _read_varint(handle)
            payload_offset = handle.tell()
        elif wire_type == 5:
            payload_offset, payload_length = handle.tell(), 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type} at {handle.tell()}")
        handle.seek(payload_length, 1)
        yield number, wire_type, payload_offset, payload_length
        handle.seek(payload_offset + payload_length)


def _read_text(handle: BinaryIO, offset: int, length: int) -> str:
    handle.seek(offset)
    return handle.read(length).decode("utf-8", errors="replace")


def _parse_node_stream(handle: BinaryIO, offset: int, length: int) -> tuple[str, str]:
    name = ""
    op_type = ""
    handle.seek(offset)
    for number, wire_type, value, payload_length in _iter_wire_fields(handle, offset + length):
        if wire_type != 2 or payload_length is None:
            continue
        if number == 3:
            name = _read_text(handle, value, payload_length)
        elif number == 4:
            op_type = _read_text(handle, value, payload_length)
    return name, op_type


def _parse_tensor_stream(
    handle: BinaryIO,
    offset: int,
    length: int,
    *,
    read_data: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {"name": "", "dtype": 0, "shape": [], "raw": None}
    handle.seek(offset)
    for number, wire_type, value, payload_length in _iter_wire_fields(handle, offset + length):
        if number == 1 and wire_type == 0:
            result["shape"].append(int(value))
        elif number == 2 and wire_type == 0:
            result["dtype"] = int(value)
        elif number == 8 and wire_type == 2 and payload_length is not None:
            result["name"] = _read_text(handle, value, payload_length)
        elif number == 9 and wire_type == 2 and payload_length is not None:
            if read_data:
                handle.seek(value)
                result["raw"] = handle.read(payload_length)
            else:
                result["raw_length"] = payload_length
    return result


def _parse_dimension_stream(handle: BinaryIO, offset: int, length: int) -> int | str:
    value: int | str = "?"
    handle.seek(offset)
    for number, wire_type, field_value, payload_length in _iter_wire_fields(handle, offset + length):
        if number == 1 and wire_type == 0:
            value = int(field_value)
        elif number == 2 and wire_type == 2 and payload_length is not None:
            value = _read_text(handle, field_value, payload_length)
    return value


def _parse_value_info_stream(handle: BinaryIO, offset: int, length: int) -> TensorInfo:
    name = ""
    dtype = 0
    shape: list[int | str] = []
    handle.seek(offset)
    for number, wire_type, value, payload_length in _iter_wire_fields(handle, offset + length):
        if number == 1 and wire_type == 2 and payload_length is not None:
            name = _read_text(handle, value, payload_length)
            continue
        if number != 2 or wire_type != 2 or payload_length is None:
            continue
        # ValueInfo.type is a TypeProto wrapper; its TensorTypeProto payload is
        # field 1 of that wrapper (not the wrapper itself).
        type_proto_end = value + payload_length
        handle.seek(value)
        for type_number, type_wire, type_value, type_length in _iter_wire_fields(handle, type_proto_end):
            if type_number != 1 or type_wire != 2 or type_length is None:
                continue
            tensor_type_end = type_value + type_length
            handle.seek(type_value)
            for tensor_number, tensor_wire, tensor_value, tensor_length in _iter_wire_fields(
                handle, tensor_type_end
            ):
                if tensor_number == 1 and tensor_wire == 0:
                    dtype = int(tensor_value)
                    continue
                if tensor_number != 2 or tensor_wire != 2 or tensor_length is None:
                    continue
                shape_end = tensor_value + tensor_length
                handle.seek(tensor_value)
                for shape_number, shape_wire, shape_value, shape_length in _iter_wire_fields(
                    handle, shape_end
                ):
                    if shape_number == 1 and shape_wire == 2 and shape_length is not None:
                        shape.append(_parse_dimension_stream(handle, shape_value, shape_length))
    return TensorInfo(name, _dtype_name(dtype), tuple(shape))


def _stream_inspect(path: str | Path) -> OnnxInspection:
    """Inspect a protobuf without reading raw initializer payloads."""

    graph: tuple[int, int] | None = None
    ir_version = 0
    opset = 0
    nodes: list[tuple[str, str]] = []
    initializers: list[InitializerInfo] = []
    inputs: list[TensorInfo] = []
    outputs: list[TensorInfo] = []
    with Path(path).open("rb") as handle:
        handle.seek(0, 2)
        model_end = handle.tell()
        handle.seek(0)
        for number, wire_type, value, payload_length in _iter_wire_fields(handle, model_end):
            if number == 1 and wire_type == 0:
                ir_version = int(value)
            elif number == 7 and wire_type == 2 and payload_length is not None:
                graph = (value, payload_length)
            elif number == 8 and wire_type == 2 and payload_length is not None:
                opset_end = value + payload_length
                handle.seek(value)
                for opset_number, opset_wire, opset_value, opset_length in _iter_wire_fields(
                    handle, opset_end
                ):
                    if opset_number == 2 and opset_wire == 0:
                        opset = int(opset_value)
        if graph is None:
            raise ValueError("ONNX model does not contain a GraphProto")
        graph_offset, graph_length = graph
        handle.seek(graph_offset)
        for number, wire_type, value, payload_length in _iter_wire_fields(handle, graph_offset + graph_length):
            if wire_type != 2 or payload_length is None:
                continue
            if number == 1:
                nodes.append(_parse_node_stream(handle, value, payload_length))
            elif number == 5:
                tensor = _parse_tensor_stream(handle, value, payload_length)
                initializers.append(
                    InitializerInfo(tensor["name"], _dtype_name(tensor["dtype"]), tuple(tensor["shape"]))
                )
            elif number == 11:
                inputs.append(_parse_value_info_stream(handle, value, payload_length))
            elif number == 12:
                outputs.append(_parse_value_info_stream(handle, value, payload_length))
    return OnnxInspection(
        model_sha256(path),
        ir_version,
        opset,
        tuple(inputs),
        tuple(outputs),
        tuple(nodes),
        tuple(initializers),
    )


_STREAM_THRESHOLD = 256 * 1024 * 1024


def inspect_onnx(path: str | Path) -> OnnxInspection:
    """Inspect graph metadata without materializing a large raw-data graph."""

    source = Path(path)
    if source.stat().st_size >= _STREAM_THRESHOLD:
        return _stream_inspect(source)
    try:
        onnx, tensor_proto = _onnx_modules()
    except OnnxDependencyError:
        return _stream_inspect(source)
    model = onnx.load(str(source), load_external_data=False)
    opset = max((int(item.version) for item in model.opset_import), default=0)
    inputs = tuple(
        TensorInfo(item.name, _dtype_name(item.type.tensor_type.elem_type, tensor_proto), _shape_from_value_info(item))
        for item in model.graph.input
    )
    outputs = tuple(
        TensorInfo(item.name, _dtype_name(item.type.tensor_type.elem_type, tensor_proto), _shape_from_value_info(item))
        for item in model.graph.output
    )
    initializers = tuple(
        InitializerInfo(item.name, _dtype_name(item.data_type, tensor_proto), tuple(int(dim) for dim in item.dims))
        for item in model.graph.initializer
    )
    nodes = tuple((node.name, node.op_type) for node in model.graph.node)
    return OnnxInspection(model_sha256(source), int(model.ir_version), opset, inputs, outputs, nodes, initializers)


def collect_onnx_node_outputs(path: str | Path) -> frozenset[str]:
    """Collect every node output name without materializing initializer payloads."""

    source = Path(path)
    outputs: set[str] = set()
    with source.open("rb") as handle:
        handle.seek(0, 2)
        model_end = handle.tell()
        handle.seek(0)
        graph: tuple[int, int] | None = None
        for number, wire_type, value, payload_length in _iter_wire_fields(handle, model_end):
            if number == 7 and wire_type == 2 and payload_length is not None:
                graph = (value, payload_length)
        if graph is None:
            raise ValueError("ONNX model does not contain a GraphProto")
        graph_offset, graph_length = graph
        handle.seek(graph_offset)
        for number, wire_type, value, payload_length in _iter_wire_fields(
            handle, graph_offset + graph_length
        ):
            if number != 1 or wire_type != 2 or payload_length is None:
                continue
            node_offset = value
            handle.seek(node_offset)
            for field_number, field_wire, field_value, field_length in _iter_wire_fields(
                handle, node_offset + payload_length
            ):
                if field_number == 2 and field_wire == 2 and field_length is not None:
                    outputs.add(_read_text(handle, field_value, field_length))
    return frozenset(outputs)


def _stream_initializer_records(path: str | Path, names: set[str]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    source = Path(path)
    with source.open("rb") as handle:
        handle.seek(0, 2)
        model_end = handle.tell()
        handle.seek(0)
        graph = None
        for number, wire_type, value, payload_length in _iter_wire_fields(handle, model_end):
            if number == 7 and wire_type == 2 and payload_length is not None:
                graph = value, payload_length
        if graph is None:
            raise ValueError("ONNX model does not contain a GraphProto")
        graph_offset, graph_length = graph
        handle.seek(graph_offset)
        for number, wire_type, value, payload_length in _iter_wire_fields(handle, graph_offset + graph_length):
            if number != 5 or wire_type != 2 or payload_length is None:
                continue
            header = _parse_tensor_stream(handle, value, payload_length)
            if header["name"] in names:
                records[header["name"]] = _parse_tensor_stream(
                    handle, value, payload_length, read_data=True
                )
    missing = sorted(names - records.keys())
    if missing:
        raise KeyError(f"requested initializers are missing: {missing}")
    return records


def _array_from_stream_record(record: Mapping[str, Any]) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("extracting ONNX arrays requires numpy") from exc
    dtype_map = {
        1: np.float32,
        2: np.uint8,
        3: np.int8,
        4: np.uint16,
        5: np.int16,
        6: np.int32,
        7: np.int64,
        9: np.bool_,
        10: np.float16,
        11: np.float64,
        12: np.uint32,
        13: np.uint64,
    }
    if record.get("raw") is None:
        raise ValueError(f"initializer {record.get('name', '<unnamed>')} has no raw_data payload")
    dtype = dtype_map.get(int(record["dtype"]))
    if dtype is None:
        raise ValueError(f"unsupported TensorProto dtype {record['dtype']}")
    values = np.frombuffer(record["raw"], dtype=dtype)
    return values.reshape(tuple(int(dim) for dim in record["shape"])).copy()


def extract_named_initializers(path: str | Path, names: Sequence[str]) -> dict[str, Any]:
    """Extract only explicitly named arrays; names are never inferred by position."""

    source = Path(path)
    requested = tuple(str(name) for name in names)
    if source.stat().st_size >= _STREAM_THRESHOLD:
        records = _stream_initializer_records(source, set(requested))
        return {name: _array_from_stream_record(records[name]) for name in requested}
    try:
        onnx, _ = _onnx_modules()
        from onnx import numpy_helper
    except (ImportError, OnnxDependencyError):
        records = _stream_initializer_records(source, set(requested))
        return {name: _array_from_stream_record(records[name]) for name in requested}
    model = onnx.load(str(source), load_external_data=True)
    available = {item.name: item for item in model.graph.initializer}
    missing = sorted(set(requested) - set(available))
    if missing:
        raise KeyError(f"requested initializers are missing: {missing}")
    return {name: numpy_helper.to_array(available[name]) for name in requested}


def extract_normalization_stats(
    path: str | Path,
    *,
    mean_name: str,
    std_name: str,
) -> dict[str, Any]:
    """Extract explicitly named mean/std initializers without positional guessing."""

    arrays = extract_named_initializers(path, (mean_name, std_name))
    if arrays[mean_name].shape != arrays[std_name].shape:
        raise ValueError("mean and std initializer shapes differ")
    return {"mean": arrays[mean_name], "std": arrays[std_name], "mean_name": mean_name, "std_name": std_name}


def save_inspection(inspection: OnnxInspection, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sha256": inspection.sha256,
        "ir_version": inspection.ir_version,
        "opset": inspection.opset,
        "inputs": [item.__dict__ for item in inspection.inputs],
        "outputs": [item.__dict__ for item in inspection.outputs],
        "nodes": [list(item) for item in inspection.nodes],
        "initializers": [item.__dict__ for item in inspection.initializers],
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
