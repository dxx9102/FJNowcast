"""Layerwise numerical diagnostics for the official full-size release model.

The diagnostic captures explicit operation boundaries and never stores the
quadratic 9216x9216 attention score tensor.  Full-model execution requires
CUDA; CPU tests exercise the tiny model and report utilities only.
"""

from __future__ import annotations

import argparse
import gc
import tempfile
from collections.abc import Iterator, MutableMapping, Sequence
from contextlib import contextmanager
from datetime import timezone
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch

from fjnowcast.models.config import full_config
from fjnowcast.models.nowcast import FuXiNowcast
from fjnowcast.onnx_graph import prepare_onnx_with_outputs
from fjnowcast.onnx_mapping import import_onnx_weights
from fjnowcast.onnx_runtime import (
    create_onnx_cuda_session,
    cuda_tf32_disabled,
    cuda_tf32_state,
    onnx_cuda_providers,
)
from fjnowcast.onnx_stream import collect_onnx_node_outputs
from fjnowcast.release_alignment_metrics import (
    AlignmentPoint,
    build_alignment_points,
    compare_alignment_point,
    validate_alignment_output_names,
    write_alignment_report,
)
from fjnowcast.release_sample import (
    DEFAULT_MEAN_PATH,
    DEFAULT_ONNX_PATH,
    DEFAULT_SAMPLE_PATH,
    DEFAULT_STD_PATH,
    ReleaseSample,
    load_release_sample,
)

DEFAULT_ARTIFACT_DIR = Path("outputs/release_alignment/manual")


def _store(captures: MutableMapping[str, torch.Tensor], key: str, value: torch.Tensor) -> None:
    captures[key] = value.detach()


@contextmanager
def _capture_hooks(
    model: FuXiNowcast, captures: MutableMapping[str, torch.Tensor]
) -> Iterator[None]:
    """Capture every required module boundary except attention score tensors."""

    handles = [
        model.decoder.patch_embed.input_proj.register_forward_hook(
            lambda _module, _inputs, output: _store(captures, "patch.conv", output)
        ),
        model.decoder.const_embed.proj.register_forward_hook(
            lambda _module, _inputs, output: _store(captures, "static.conv", output)
        ),
    ]
    rope_methods = []
    for stage_index, layer in enumerate(model.decoder.layers):
        for block_index, block in enumerate(layer.blocks):
            prefix = f"block.{stage_index}.{block_index}"
            if stage_index == 0 and block_index == 0:
                original_apply_rope = block.attn._apply_rope
                rope_call = 0

                def capture_rope(attention: Any, values: torch.Tensor) -> torch.Tensor:
                    nonlocal rope_call
                    rotated = original_apply_rope(values)
                    key = "block.0.0.q_rope" if rope_call == 0 else "block.0.0.k_rope"
                    _store(captures, key, rotated)
                    rope_call += 1
                    return rotated

                block.attn._apply_rope = MethodType(capture_rope, block.attn)
                rope_methods.append(block.attn)
            modules = {
                "norm1": block.norm1,
                "wq": block.attn.wq,
                "wk": block.attn.wk,
                "wv": block.attn.wv,
                "wo": block.attn.wo,
                "norm2": block.norm2,
            }
            for suffix, module in modules.items():
                key = f"{prefix}.{suffix}"
                handles.append(
                    module.register_forward_hook(
                        lambda _module, _inputs, output, key=key: _store(captures, key, output)
                    )
                )
            context_key = f"{prefix}.attention_context"
            handles.append(
                block.attn.wo.register_forward_pre_hook(
                    lambda _module, inputs, key=context_key: _store(captures, key, inputs[0])
                )
            )
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for attention in rope_methods:
            del attention._apply_rope


def _resolve_cuda_device(device: torch.device | str | None) -> torch.device:
    requested = torch.device("cuda" if device is None or str(device) == "auto" else device)
    if requested.type != "cuda":
        raise RuntimeError("the full release model requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("the full release model requires CUDA, but torch.cuda is unavailable")
    return requested


def _onnx_cuda_providers() -> list[tuple[str, dict[str, str]]]:
    """Return an isolated ONNX Runtime CUDA provider configuration."""

    return onnx_cuda_providers()


def _onnx_cuda_session(onnx_path: str | Path) -> Any:
    return create_onnx_cuda_session(
        onnx_path,
        purpose="release alignment",
        preserve_intermediates=True,
    )


def _run_onnx_intermediates(
    sample: ReleaseSample, points: Sequence[AlignmentPoint], onnx_path: str | Path
) -> dict[str, np.ndarray]:
    available_outputs = collect_onnx_node_outputs(onnx_path)
    validate_alignment_output_names(points, available_outputs)
    start_time = sample.times[2].astimezone(timezone.utc)
    feed = {
        "input": sample.raw[:3].unsqueeze(0).detach().cpu().numpy(),
        "step": np.zeros(1, dtype=np.float32),
        "hour": np.full(1, start_time.hour / 24.0, dtype=np.float32),
        "doy": np.full(1, min(start_time.timetuple().tm_yday, 365) / 365.0, dtype=np.float32),
    }
    names = [point.onnx_output_name for point in points]
    temporary_directory = tempfile.TemporaryDirectory(
        prefix="fjnowcast-release-alignment-"
    )
    try:
        prepared_onnx_path = prepare_onnx_with_outputs(
            onnx_path,
            names,
            Path(temporary_directory.name) / "model.onnx",
        )
        session = _onnx_cuda_session(prepared_onnx_path)
        try:
            values = session.run(names, feed)
            # session.run returns independent CPU ndarrays; retaining them directly
            # avoids duplicating the multi-gigabyte set of intermediate results.
            return dict(zip(names, values))
        finally:
            del session
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        temporary_directory.cleanup()


def _run_pytorch_capture(
    sample: ReleaseSample, onnx_path: str | Path, device: torch.device
) -> dict[str, torch.Tensor]:
    model = FuXiNowcast(full_config()).eval()
    import_onnx_weights(model, onnx_path, strict=True)
    model.to(device)
    captures: dict[str, torch.Tensor] = {}
    step = torch.zeros(1, dtype=torch.float32, device=device)
    hour = torch.full((1,), sample.times[2].hour / 24.0, dtype=torch.float32, device=device)
    doy = torch.full(
        (1,),
        min(sample.times[2].timetuple().tm_yday, 365) / 365.0,
        dtype=torch.float32,
        device=device,
    )
    with _capture_hooks(model, captures), torch.inference_mode():
        model(sample.history.to(device), step, hour, doy, capture=captures)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return captures


def run_release_layerwise_alignment(
    sample: ReleaseSample | str | Path | None = None,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    *,
    mean_path: str | Path = DEFAULT_MEAN_PATH,
    std_path: str | Path = DEFAULT_STD_PATH,
    device: torch.device | str | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Run one diagnostic first step and return the complete point report."""

    resolved_device = _resolve_cuda_device(device)
    if sample is None:
        release_sample = load_release_sample(DEFAULT_SAMPLE_PATH, mean_path=mean_path, std_path=std_path)
    elif isinstance(sample, ReleaseSample):
        release_sample = sample
    else:
        release_sample = load_release_sample(sample, mean_path=mean_path, std_path=std_path)
    config = full_config()
    points = build_alignment_points(
        stages=config.stages,
        blocks_per_stage=config.blocks_per_stage,
        heads=config.attention_heads,
        head_dim=config.head_dim,
    )
    tf32 = {"cuda_available": torch.cuda.is_available(), "original": cuda_tf32_state()}
    with cuda_tf32_disabled():
        tf32["diagnostic"] = cuda_tf32_state()
        onnx_values = _run_onnx_intermediates(release_sample, points, onnx_path)
        pytorch_values = _run_pytorch_capture(release_sample, onnx_path, resolved_device)
        reports = []
        for point in points:
            if point.pytorch_key not in pytorch_values:
                raise KeyError(f"PyTorch capture is missing {point.pytorch_key}")
            reports.append(
                compare_alignment_point(
                    pytorch_values[point.pytorch_key],
                    onnx_values[point.onnx_output_name],
                    point,
                    atol=atol,
                    rtol=rtol,
                )
            )
        first_divergence = next(
            (report["point"] for report in reports if report["diverged"]),
            None,
        )
    tf32["restored"] = cuda_tf32_state()
    if isinstance(sample, (str, Path)):
        sample_description = str(sample)
    elif sample is None:
        sample_description = str(DEFAULT_SAMPLE_PATH)
    else:
        sample_description = "in-memory"
    return {
        "schema_version": 1,
        "sample_path": sample_description,
        "onnx_path": str(onnx_path),
        "device": str(resolved_device),
        "start_time": release_sample.times[2].astimezone(timezone.utc).isoformat(),
        "atol": atol,
        "rtol": rtol,
        "point_count": len(points),
        "first_divergence": first_divergence,
        "allclose": first_divergence is None,
        "tf32": tf32,
        "onnx_provider_options": {
            provider: dict(options) for provider, options in _onnx_cuda_providers()
        },
        "onnx_graph_optimization": "disabled",
        "onnx_diagnostic_graph": "requested_graph_outputs",
        "onnx_diagnostic_output_count": len(points),
        "points": reports,
    }


def _format_optional(value: float | None) -> str:
    return "-" if value is None else f"{value:.6g}"


def _print_report(report: dict[str, Any]) -> None:
    print(f"{'point':38} {'max_abs':>11} {'mean_abs':>11} {'cosine':>10} {'mismatch':>10}")
    for point in report["points"]:
        print(
            f"{point['point']:38} {_format_optional(point['max_abs_error']):>11} "
            f"{_format_optional(point['mean_abs_error']):>11} "
            f"{_format_optional(point['cosine_similarity']):>10} "
            f"{point['mismatch_fraction']:>10.6f}"
        )
    print(f"first_divergence: {report['first_divergence']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH)
    parser.add_argument("--mean-path", type=Path, default=DEFAULT_MEAN_PATH)
    parser.add_argument("--std-path", type=Path, default=DEFAULT_STD_PATH)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = run_release_layerwise_alignment(
        args.sample_path,
        args.onnx_path,
        mean_path=args.mean_path,
        std_path=args.std_path,
        device=args.device,
        atol=args.atol,
        rtol=args.rtol,
    )
    json_path, csv_path = write_alignment_report(report, args.artifact_dir)
    _print_report(report)
    print(f"wrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AlignmentPoint",
    "DEFAULT_ARTIFACT_DIR",
    "build_alignment_points",
    "compare_alignment_point",
    "run_release_layerwise_alignment",
    "validate_alignment_output_names",
    "write_alignment_report",
]
