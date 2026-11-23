"""Compatibility facade for ONNX inspection, mapping, and alignment helpers.

The implementation is split between :mod:`onnx_stream` (large-file protobuf
inspection and named extraction) and :mod:`onnx_mapping` (explicit weight
mapping).  Existing imports from this module remain supported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from fjnowcast.data.static import model_sha256
from fjnowcast.onnx_mapping import (
    MappingSpec,
    WeightImportReport,
    WeightMappingError,
    build_onnx_mapping,
    generate_initializer_mapping,
    generate_mapping_spec,
    import_onnx_weights,
)
from fjnowcast.onnx_stream import (
    InitializerInfo,
    OnnxDependencyError,
    OnnxInspection,
    TensorInfo,
    extract_named_initializers,
    extract_normalization_stats,
    inspect_onnx,
    save_inspection,
)


def compare_outputs(
    pytorch_outputs: Sequence[torch.Tensor],
    onnx_outputs: Sequence[Any],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Compare the two published inference outputs and report worst errors."""

    if len(pytorch_outputs) != len(onnx_outputs):
        raise ValueError("PyTorch and ONNX output counts differ")
    reports = []
    for index, (torch_output, onnx_output) in enumerate(zip(pytorch_outputs, onnx_outputs)):
        reference = torch.as_tensor(onnx_output, device=torch_output.device, dtype=torch_output.dtype)
        difference = (torch_output - reference).abs()
        reports.append(
            {
                "output": index,
                "max_absolute_error": float(difference.max()),
                "mean_absolute_error": float(difference.mean()),
                "allclose": bool(torch.allclose(torch_output, reference, atol=atol, rtol=rtol)),
            }
        )
    return {
        "outputs": reports,
        "allclose": all(item["allclose"] for item in reports),
        "atol": atol,
        "rtol": rtol,
    }


def alignment_skip_reason(model_name: str, device: torch.device, runtime_available: bool) -> str | None:
    if not runtime_available:
        return "onnxruntime is not installed"
    if model_name == "full" and device.type != "cuda":
        return "full ONNX alignment is reserved for GPU/large-memory integration tests"
    return None


def run_alignment(
    model: torch.nn.Module,
    onnx_path: str | Path,
    inputs: Mapping[str, torch.Tensor],
    *,
    model_name: str = "full",
    device: torch.device | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Run ONNX Runtime comparison or return an explicit resource/dependency skip.

    Input validation intentionally precedes optional dependency checks.  An
    empty input dictionary is an error in both environments, never a
    convenient skip.
    """

    required = {"input", "step", "hour", "doy"}
    if set(inputs) != required:
        raise ValueError(f"alignment inputs must be exactly {sorted(required)}")
    device = device or next(model.parameters()).device
    try:
        import onnxruntime as ort
    except ImportError:
        return {"skipped": True, "reason": "onnxruntime is not installed"}
    reason = alignment_skip_reason(model_name, device, runtime_available=True)
    if reason is not None:
        return {"skipped": True, "reason": reason}
    torch_output = model(inputs["input"], inputs["step"], inputs["hour"], inputs["doy"], return_aux=False)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {name: value.detach().cpu().numpy() for name, value in inputs.items()}
    onnx_outputs = session.run(None, feed)
    return compare_outputs(
        (torch_output.next_history, torch_output.prediction),
        onnx_outputs,
        atol=atol,
        rtol=rtol,
    )


__all__ = [
    "OnnxDependencyError",
    "TensorInfo",
    "InitializerInfo",
    "OnnxInspection",
    "inspect_onnx",
    "extract_named_initializers",
    "extract_normalization_stats",
    "save_inspection",
    "MappingSpec",
    "WeightImportReport",
    "WeightMappingError",
    "generate_initializer_mapping",
    "build_onnx_mapping",
    "generate_mapping_spec",
    "import_onnx_weights",
    "compare_outputs",
    "alignment_skip_reason",
    "run_alignment",
    "model_sha256",
]
