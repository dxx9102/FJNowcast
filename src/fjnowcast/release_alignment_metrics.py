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

    points = [
        _point("normalized.last_local", "/Cast_9_output_0", "last_local_nchw"),
        _point("tsp.output", "/decoder/Add_1_output_0"),
        _point("history.sanitized", "/decoder/ScatterND_output_0"),
        _point("patch.conv", "/decoder/patch_embed/input_proj/Conv_output_0"),
        _point("patch.norm", "/decoder/patch_embed/norm/Mul_2_output_0"),
        _point("static.conv", "/decoder/const_embed/proj/Conv_output_0"),
        _point("static.norm", "/decoder/const_embed/norm/Mul_2_output_0"),
        _point("tokens.patch_plus_static", "/decoder/Add_4_output_0"),
        _point("time.condition", "/decoder/Add_7_output_0"),
    ]
    fusion_names = (
        "/decoder/Where_6_output_0",
        "/decoder/Where_8_output_0",
        "/decoder/Where_10_output_0",
        "/decoder/Where_12_output_0",
    )
    for stage in range(stages):
        for block in range(blocks_per_stage):
            prefix = f"block.{stage}.{block}"
            onnx_prefix = f"/decoder/layers.{stage}/blocks.{block}"
            points.extend(
                (
                    _point(f"{prefix}.norm1", f"{onnx_prefix}/norm1/Mul_1_output_0"),
                    _point(f"{prefix}.wq", f"{onnx_prefix}/attn/wq/MatMul_output_0"),
                    _point(f"{prefix}.wk", f"{onnx_prefix}/attn/wk/MatMul_output_0"),
                    _point(f"{prefix}.wv", f"{onnx_prefix}/attn/wv/MatMul_output_0"),
                    *(
                        (
                            _point(
                                f"{prefix}.q_rope",
                                f"{onnx_prefix}/attn/Reshape_5_output_0",
                            ),
                            _point(
                                f"{prefix}.k_rope",
                                f"{onnx_prefix}/attn/Reshape_6_output_0",
                            ),
                        )
                        if stage == 0 and block == 0
                        else ()
                    ),
                    _point(
                        f"{prefix}.attention_context",
                        f"{onnx_prefix}/attn/MatMul_1_output_0",
                        "tokens_to_heads",
                        heads,
                        head_dim,
                    ),
                    _point(f"{prefix}.wo", f"{onnx_prefix}/attn/wo/MatMul_output_0"),
                    _point(f"{prefix}.norm2", f"{onnx_prefix}/norm2/Mul_1_output_0"),
                    _point(f"{prefix}.output", f"{onnx_prefix}/Add_4_output_0"),
                )
            )
        points.extend(
            (
                _point(f"stage.{stage}.feature", f"/decoder/Add_{8 + stage * 2}_output_0"),
                _point(f"stage.{stage}.prediction", f"/decoder/pred_layer.{stage}/Concat_output_0"),
                _point(f"stage.{stage}.fusion", fusion_names[stage]),
            )
        )
    points.extend(
        (
            _point("denormalized.prediction", "onnx::Concat_8032"),
            _point("next_history", "8051"),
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
