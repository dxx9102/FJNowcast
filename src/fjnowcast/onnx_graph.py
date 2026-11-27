"""Prepare ONNX graph copies with explicitly observable intermediate outputs."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import onnx
from onnx import TensorProto, helper

_MISSING_NAME_PREVIEW = 10


def _format_names(names: Sequence[str], limit: int = _MISSING_NAME_PREVIEW) -> str:
    preview = ", ".join(repr(name) for name in names[:limit])
    if len(names) > limit:
        preview += f", ... ({len(names) - limit} more)"
    return preview


def prepare_onnx_with_outputs(
    source_path: str | Path,
    output_names: Sequence[str],
    destination_path: str | Path,
) -> Path:
    """Write an ONNX copy whose graph exposes every requested node output.

    ONNX Runtime's Python ``session.run`` API only accepts graph outputs.  This
    function performs a protobuf load and appends missing graph outputs without
    running shape inference.  The release model is approximately 1.9 GB, so the
    materialized copy is similarly large; callers should place it in an
    appropriate temporary directory and remove it after the diagnostic run.
    """

    source = Path(source_path)
    destination = Path(destination_path)
    if source.resolve() == destination.resolve():
        raise ValueError("source_path and destination_path must be different")
    requested = tuple(output_names)
    if not requested:
        raise ValueError("output_names must not be empty")

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in requested:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(f"duplicate requested ONNX output names: {_format_names(duplicates)}")

    model = onnx.load(str(source), load_external_data=False)
    graph = model.graph
    node_outputs = {name for node in graph.node for name in node.output}
    missing = [name for name in requested if name not in node_outputs]
    if missing:
        raise ValueError(
            f"{len(missing)} requested ONNX outputs are absent from node outputs: "
            f"{_format_names(missing)}"
        )

    existing_outputs = {value_info.name for value_info in graph.output}
    for name in requested:
        if name not in existing_outputs:
            graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
            existing_outputs.add(name)

    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp.onnx",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        onnx.save(model, str(temporary_path))
        temporary_path.replace(destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


__all__ = ["prepare_onnx_with_outputs"]
