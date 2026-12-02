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


def _external_data_files(model: onnx.ModelProto, source_dir: Path) -> tuple[tuple[Path, Path], ...]:
    """Resolve model external data locations while rejecting path escapes."""

    files: dict[Path, Path] = {}
    tensors = list(model.graph.initializer)
    for sparse in model.graph.sparse_initializer:
        tensors.extend((sparse.values, sparse.indices))
    for tensor in tensors:
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        metadata = {item.key: item.value for item in tensor.external_data}
        location = metadata.get("location")
        if not location:
            raise ValueError(f"external initializer {tensor.name!r} has no location")
        relative = Path(location)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe external data location for {tensor.name!r}: {location!r}")
        source_file = (source_dir / relative).resolve(strict=True)
        try:
            source_file.relative_to(source_dir.resolve(strict=True))
        except ValueError as exc:
            raise ValueError(f"external data location escapes source directory: {location!r}") from exc
        if not source_file.is_file():
            raise ValueError(f"external data file is not a regular file: {source_file}")
        files[relative] = source_file
    return tuple(files.items())


def _link_external_data(files: Sequence[tuple[Path, Path]], destination_dir: Path) -> list[Path]:
    """Make destination-relative links to source data without copying weights."""

    created: list[Path] = []
    try:
        for relative, source_file in files:
            link = destination_dir / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.exists() or link.is_symlink():
                if not link.is_symlink() or link.resolve() != source_file:
                    raise FileExistsError(f"diagnostic external data path already exists: {link}")
                continue
            link.symlink_to(source_file)
            created.append(link)
    except BaseException:
        for link in reversed(created):
            link.unlink(missing_ok=True)
        raise
    return created


def prepare_onnx_with_outputs(
    source_path: str | Path,
    output_names: Sequence[str],
    destination_path: str | Path,
) -> Path:
    """Write an ONNX copy whose graph exposes every requested node output.

    ONNX Runtime's Python ``session.run`` API only accepts graph outputs.  This
    function performs a protobuf load and appends missing graph outputs without
    running shape inference. The v2 release graph is approximately 170 MB and
    references external weights; those files are made available beside the
    destination through validated symlinks so the 1.7 GB weight file is not
    copied.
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
    external_files = _external_data_files(model, source.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp.onnx",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    created_links: list[Path] = []
    try:
        created_links = _link_external_data(external_files, destination.parent)
        onnx.save(model, str(temporary_path))
        temporary_path.replace(destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        for link in reversed(created_links):
            link.unlink(missing_ok=True)
        raise
    return destination


__all__ = ["prepare_onnx_with_outputs"]
