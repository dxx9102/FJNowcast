"""On-demand extraction of explicitly named ONNX external initializers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any


def iter_named_initializers(path: str | Path, names: Sequence[str]) -> Iterator[tuple[str, Any]]:
    """Yield named arrays while reading only each external tensor's byte range."""

    import numpy as np

    from fjnowcast.onnx_stream import (
        _STREAM_THRESHOLD,
        OnnxDependencyError,
        _array_from_stream_record,
        _onnx_modules,
        _stream_initializer_records,
    )

    source = Path(path)
    requested = tuple(str(name) for name in names)
    try:
        onnx, _ = _onnx_modules()
        from onnx import numpy_helper
    except (ImportError, OnnxDependencyError):
        if source.stat().st_size < _STREAM_THRESHOLD:
            raise
        records = _stream_initializer_records(source, set(requested))
        for name in requested:
            yield name, _array_from_stream_record(records[name])
        return

    model = onnx.load(str(source), load_external_data=False)
    available = {item.name: item for item in model.graph.initializer}
    missing = sorted(set(requested) - set(available))
    if missing:
        raise KeyError(f"requested initializers are missing: {missing}")
    model_directory = source.parent.resolve()
    for name in requested:
        tensor = available[name]
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            yield name, numpy_helper.to_array(tensor)
            continue
        metadata = {entry.key: entry.value for entry in tensor.external_data}
        if not {"location", "offset", "length"}.issubset(metadata):
            raise ValueError(f"external initializer {name!r} lacks location, offset, or length")
        sidecar = (model_directory / metadata["location"]).resolve()
        if not sidecar.is_relative_to(model_directory):
            raise ValueError(
                f"external initializer {name!r} location escapes model directory: "
                f"{metadata['location']!r}"
            )
        offset, length = int(metadata["offset"]), int(metadata["length"])
        if offset < 0 or length < 0:
            raise ValueError(f"external initializer {name!r} has a negative byte range")
        try:
            element_dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"external initializer {name!r} has unsupported dtype {tensor.data_type}") from exc
        expected_length = int(np.prod(tuple(tensor.dims), dtype=np.int64)) * np.dtype(element_dtype).itemsize
        if length != expected_length:
            raise ValueError(f"external initializer {name!r} declares {length} bytes, expected {expected_length}")
        sidecar_size = sidecar.stat().st_size
        if offset + length > sidecar_size:
            raise ValueError(
                f"external initializer {name!r} range [{offset}, {offset + length}) "
                f"exceeds {sidecar} size {sidecar_size}"
            )
        with sidecar.open("rb") as handle:
            handle.seek(offset)
            raw = handle.read(length)
        if len(raw) != length:
            raise ValueError(f"external initializer {name!r} is truncated in {sidecar}")
        external_tensor = onnx.TensorProto()
        external_tensor.CopyFrom(tensor)
        external_tensor.ClearField("external_data")
        external_tensor.data_location = onnx.TensorProto.DEFAULT
        external_tensor.raw_data = raw
        yield name, numpy_helper.to_array(external_tensor)
