"""Shared ONNX Runtime session settings and CUDA numerical precision controls."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

ONNX_CUDA_PROVIDER = "CUDAExecutionProvider"
ONNX_CUDA_PROVIDER_OPTIONS = {"use_tf32": "0"}


def onnx_cuda_providers() -> list[tuple[str, dict[str, str]]]:
    """Return an isolated CUDA provider configuration with TF32 disabled."""

    return [(ONNX_CUDA_PROVIDER, dict(ONNX_CUDA_PROVIDER_OPTIONS))]


def build_onnx_session_options(ort: Any, *, preserve_intermediates: bool = False) -> Any:
    """Build deterministic ORT scheduling options for the release comparison.

    ORT otherwise creates a large default CPU thread pool.  On Slurm nodes whose
    cpuset contains non-contiguous CPUs, that pool can emit repeated
    ``pthread_setaffinity_np`` errors.  One intra-op and one inter-op thread
    avoid the affinity setup for this single-model comparison workload.  When
    intermediate outputs are required, all graph optimizations are disabled so
    ORT cannot remove or rename nodes that are addressed by ``session.run``.
    """

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if preserve_intermediates:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return options


def create_onnx_cuda_session(
    onnx_path: str | Path,
    *,
    purpose: str,
    preserve_intermediates: bool = False,
) -> Any:
    """Create a CUDA ORT session using the shared execution and precision policy."""

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(f"{purpose} requires onnxruntime-gpu") from exc
    available = tuple(ort.get_available_providers())
    if ONNX_CUDA_PROVIDER not in available:
        raise RuntimeError(
            f"{purpose} requires ONNX Runtime CUDAExecutionProvider; "
            f"available providers: {available}"
        )
    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=build_onnx_session_options(
                ort,
                preserve_intermediates=preserve_intermediates,
            ),
            providers=onnx_cuda_providers(),
        )
    except Exception as exc:
        raise RuntimeError(f"could not create ONNX Runtime CUDA session for {purpose}: {exc}") from exc
    if ONNX_CUDA_PROVIDER not in tuple(session.get_providers()):
        del session
        raise RuntimeError(f"ONNX Runtime did not activate CUDAExecutionProvider for {purpose}")
    return session


def cuda_tf32_state() -> dict[str, bool]:
    """Return the current PyTorch CUDA TF32 settings."""

    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


def set_cuda_tf32(enabled: bool) -> None:
    """Set both PyTorch CUDA TF32 controls to the same value."""

    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def restore_cuda_tf32(state: dict[str, bool]) -> None:
    """Restore a state returned by :func:`cuda_tf32_state`."""

    torch.backends.cuda.matmul.allow_tf32 = state["matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = state["cudnn_allow_tf32"]


@contextmanager
def cuda_tf32_disabled() -> Iterator[None]:
    """Temporarily disable both PyTorch CUDA TF32 controls."""

    original = cuda_tf32_state()
    set_cuda_tf32(False)
    try:
        yield
    finally:
        restore_cuda_tf32(original)


__all__ = [
    "ONNX_CUDA_PROVIDER",
    "ONNX_CUDA_PROVIDER_OPTIONS",
    "build_onnx_session_options",
    "create_onnx_cuda_session",
    "cuda_tf32_disabled",
    "cuda_tf32_state",
    "onnx_cuda_providers",
    "restore_cuda_tf32",
    "set_cuda_tf32",
]
