"""Read-only extraction of the two static fields embedded in the published ONNX."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StaticFieldMetadata:
    model_sha256: str
    initializer_name: str
    dtype: str
    shape: tuple[int, ...]
    minimum: float
    maximum: float
    continuous_name: str = "static_continuous_0"
    mask_name: str = "land_sea_mask"


@dataclass
class StaticFields:
    continuous: Any
    land_sea_mask: Any
    metadata: StaticFieldMetadata

    def as_dict(self) -> dict[str, Any]:
        return {"static_continuous_0": self.continuous, "land_sea_mask": self.land_sea_mask}


def model_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _select_static(name_to_array: Mapping[str, Any]) -> tuple[str, Any]:
    candidates = []
    for name, array in name_to_array.items():
        shape = tuple(int(dim) for dim in getattr(array, "shape", ()))
        if len(shape) == 4 and shape[0] == 1 and shape[1] == 2:
            candidates.append((name, array))
    if len(candidates) != 1:
        names = [name for name, _ in candidates]
        raise ValueError(f"expected one [1,2,H,W] static initializer, found {names}")
    return candidates[0]


def extract_static_from_initializers(
    initializers: Mapping[str, Any],
    *,
    model_hash: str = "unknown",
) -> StaticFields:
    """Extract static channels from an initializer mapping, useful for unit tests."""

    name, array = _select_static(initializers)
    try:
        import numpy as np

        values = np.asarray(array)
        if not np.isfinite(values).all():
            raise ValueError("static initializer contains non-finite values")
        continuous = values[0, 0].copy()
        mask = values[0, 1].copy()
        minimum, maximum = float(values.min()), float(values.max())
        dtype = str(values.dtype)
    except ImportError as exc:
        raise RuntimeError("static extraction requires numpy") from exc
    metadata = StaticFieldMetadata(model_hash, name, dtype, tuple(values.shape), minimum, maximum)
    return StaticFields(continuous=continuous, land_sea_mask=mask, metadata=metadata)


def extract_static_fields(onnx_path: str | Path) -> StaticFields:
    """Extract static fields from an ONNX file without modifying the model."""

    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("extract_static_fields requires the optional onnx dependency") from exc
    model = onnx.load(str(onnx_path), load_external_data=False)
    candidates = [
        item.name
        for item in model.graph.initializer
        if len(item.dims) == 4 and tuple(item.dims[:2]) == (1, 2)
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one [1,2,H,W] static initializer, found {candidates}")
    # Import after metadata inspection to avoid a module cycle: onnx_stream
    # imports model_sha256 from this module.
    from fjnowcast.onnx_stream import extract_named_initializers

    array = extract_named_initializers(onnx_path, candidates)[candidates[0]]
    return extract_static_from_initializers(
        {candidates[0]: array},
        model_hash=model_sha256(onnx_path),
    )


def save_static_fields(fields: StaticFields, output_path: str | Path) -> None:
    """Write arrays and provenance metadata to an explicit output path."""

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("save_static_fields requires numpy") from exc
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, static_continuous_0=fields.continuous, land_sea_mask=fields.land_sea_mask)
    metadata_path = output.with_suffix(output.suffix + ".json")
    metadata_path.write_text(json.dumps(asdict(fields.metadata), indent=2), encoding="utf-8")
