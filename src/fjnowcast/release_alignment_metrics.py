"""Explicit mapping, comparison metrics, and reports for release diagnostics."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from fjnowcast.release_sample import ATMOSPHERE_CHANNELS, RELEASE_CHANNELS

Layout = Literal["identity", "tokens_to_heads", "last_local_nchw"]


@dataclass(frozen=True)
class AlignmentPoint:
    """One ordered PyTorch/ONNX comparison boundary."""

    name: str
    pytorch_key: str
    onnx_output_name: str
    layout: Layout = "identity"
    heads: int | None = None
    head_dim: int | None = None


def _point(
    name: str,
    onnx_output_name: str,
    layout: Layout = "identity",
    heads: int | None = None,
    head_dim: int | None = None,
) -> AlignmentPoint:
    return AlignmentPoint(name, name, onnx_output_name, layout, heads, head_dim)


def build_alignment_points(
    *,
    stages: int = 4,
    blocks_per_stage: int = 6,
    heads: int = 24,
    head_dim: int = 42,
) -> tuple[AlignmentPoint, ...]:
    """Build the explicit execution-order mapping for the release graph."""

    block_outputs = (
        "v00711", "v00956", "v01201", "v01446", "v01691", "v01936",
        "v02181", "v02426", "v02671", "v02916", "v03161", "v03406",
        "v03651", "v03896", "v04141", "v04386", "v04631", "v04876",
        "v05121", "v05366", "v05611", "v05856", "v06101", "v06346",
    )
    if stages * blocks_per_stage != len(block_outputs):
        raise ValueError("release alignment supports exactly 24 decoder blocks")

    points = [
        _point("normalized.last_local", "v96589", "last_local_nchw"),
        _point("tsp.output", "v00314"),
        _point("history.sanitized", "v00363"),
        _point("patch.conv", "v00366"),
        _point("patch.norm", "v00391"),
        _point("static.conv", "v00392"),
        _point("static.norm", "v00417"),
        _point("tokens.patch_plus_static", "v00418"),
        _point("time.condition", "v00466"),
    ]
    first_block = "block.0.0"
    points.extend(
        (
            _point(f"{first_block}.adaln", "v00469"),
            _point(f"{first_block}.norm1", "v00502"),
            _point(f"{first_block}.attn.modulated", "v00505"),
            _point(f"{first_block}.q", "v00512"),
            _point(f"{first_block}.k", "v00513"),
            _point(f"{first_block}.v", "v00514"),
            _point(f"{first_block}.q.rope", "v00625"),
            _point(f"{first_block}.k.rope", "v00638"),
            _point(f"{first_block}.attn.context", "v00667"),
            _point(f"{first_block}.attn.projection", "v00668"),
            _point(f"{first_block}.attn.residual", "v00670"),
            _point(f"{first_block}.norm2", "v00681"),
            _point(f"{first_block}.mlp.modulated", "v00684"),
            _point(f"{first_block}.mlp.fc1", "v00685"),
            _point(f"{first_block}.mlp.gated", "v00708"),
            _point(f"{first_block}.mlp.fc2", "v00709"),
        )
    )
    for stage in range(stages):
        for block in range(blocks_per_stage):
            prefix = f"block.{stage}.{block}"
            block_index = stage * blocks_per_stage + block
            points.append(_point(f"{prefix}.output", block_outputs[block_index]))
    points.extend(
        (
            _point("decoder.final_residual", "v06347"),
            _point("prediction.normalized", "v06496"),
            _point("prediction.fused", "v06539"),
            AlignmentPoint("forecast", "denormalized.prediction", "forecast"),
            AlignmentPoint("history", "next_history", "history"),
        )
    )
    return tuple(points)


def validate_alignment_output_names(
    points: Sequence[AlignmentPoint], available_outputs: set[str] | frozenset[str]
) -> None:
    """Raise a focused error if any requested graph output is absent."""

    missing = [
        f"{point.name}: {point.onnx_output_name}"
        for point in points
        if point.onnx_output_name not in available_outputs
    ]
    if missing:
        preview = "\n".join(missing[:20])
        raise ValueError(f"release ONNX is missing {len(missing)} alignment outputs:\n{preview}")


def _layout_pytorch(values: torch.Tensor, point: AlignmentPoint) -> torch.Tensor:
    if point.layout != "tokens_to_heads":
        return values
    if point.heads is None or point.head_dim is None:
        raise ValueError(f"attention layout for {point.name} lacks head dimensions")
    batch, length, projected = values.shape
    expected = point.heads * point.head_dim
    if projected != expected:
        return values
    return values.reshape(batch, length, point.heads, point.head_dim).transpose(1, 2)


def _layout_onnx(values: np.ndarray, point: AlignmentPoint) -> np.ndarray:
    if point.layout != "last_local_nchw":
        return values
    if values.ndim != 5 or values.shape[1] != 3 or values.shape[2] != RELEASE_CHANNELS:
        return values
    return values[:, -1, ATMOSPHERE_CHANNELS:]


def _finite_ratio(values: torch.Tensor) -> float:
    return float(torch.isfinite(values).float().mean()) if values.numel() else 1.0


def _cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float | None:
    if not left.numel():
        return None
    left64 = left.to(torch.float64).reshape(-1)
    right64 = right.to(torch.float64).reshape(-1)
    denominator = torch.linalg.vector_norm(left64) * torch.linalg.vector_norm(right64)
    if not torch.isfinite(denominator) or float(denominator) == 0.0:
        return 1.0 if torch.equal(left64, right64) else 0.0
    return float(torch.dot(left64, right64) / denominator)


def compare_alignment_point(
    pytorch_value: torch.Tensor,
    onnx_value: Any,
    point: AlignmentPoint,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Compare one explicit boundary, including layout, shape, dtype and errors."""

    pytorch_located = _layout_pytorch(pytorch_value.detach().cpu(), point)
    onnx_array = _layout_onnx(np.asarray(onnx_value), point)
    onnx_tensor_untyped = torch.from_numpy(onnx_array.copy())
    result: dict[str, Any] = {
        "point": point.name,
        "pytorch_key": point.pytorch_key,
        "onnx_output_name": point.onnx_output_name,
        "layout": point.layout,
        "pytorch_shape": list(pytorch_located.shape),
        "onnx_shape": list(onnx_tensor_untyped.shape),
        "pytorch_dtype": str(pytorch_located.dtype),
        "onnx_dtype": str(onnx_tensor_untyped.dtype),
        "dtype_match": pytorch_located.dtype == onnx_tensor_untyped.dtype,
        "pytorch_finite_ratio": _finite_ratio(pytorch_located),
        "onnx_finite_ratio": _finite_ratio(onnx_tensor_untyped),
        "atol": atol,
        "rtol": rtol,
    }
    if pytorch_located.shape != onnx_tensor_untyped.shape:
        result.update(
            {
                "finite_ratio": 0.0,
                "max_abs_error": None,
                "mean_abs_error": None,
                "rmse": None,
                "cosine_similarity": None,
                "allclose": False,
                "mismatch_count": None,
                "mismatch_fraction": 1.0,
                "diverged": True,
            }
        )
        return result
    onnx_tensor = onnx_tensor_untyped.to(dtype=pytorch_located.dtype)
    finite = torch.isfinite(pytorch_located) & torch.isfinite(onnx_tensor)
    difference = (pytorch_located - onnx_tensor).abs()
    finite_difference = difference[finite]
    element_count = pytorch_located.numel()
    close = (difference <= onnx_tensor.abs() * rtol + atol) & finite
    mismatch_count = int((~close).sum()) if element_count else 0
    allclose = bool(
        result["dtype_match"]
        and finite.all()
        and torch.allclose(pytorch_located, onnx_tensor, atol=atol, rtol=rtol)
    )
    result.update(
        {
            "finite_ratio": float(finite.float().mean()) if element_count else 1.0,
            "max_abs_error": float(finite_difference.max()) if finite_difference.numel() else None,
            "mean_abs_error": float(finite_difference.mean()) if finite_difference.numel() else None,
            "rmse": float(torch.sqrt(finite_difference.square().mean()))
            if finite_difference.numel()
            else None,
            "cosine_similarity": _cosine_similarity(pytorch_located[finite], onnx_tensor[finite]),
            "allclose": allclose,
            "mismatch_count": mismatch_count,
            "mismatch_fraction": mismatch_count / element_count if element_count else 0.0,
            "diverged": not allclose,
        }
    )
    return result


def write_alignment_report(report: dict[str, Any], artifact_dir: str | Path) -> tuple[Path, Path]:
    """Write the JSON report and one CSV row per alignment point."""

    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "metrics.json"
    csv_path = output / "metrics.csv"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    rows = []
    for point in report["points"]:
        row = dict(point)
        row["pytorch_shape"] = "x".join(str(value) for value in point["pytorch_shape"])
        row["onnx_shape"] = "x".join(str(value) for value in point["onnx_shape"])
        rows.append(row)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["point"])
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
