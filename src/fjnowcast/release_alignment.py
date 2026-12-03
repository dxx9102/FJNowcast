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
    DEFAULT_ONNX_PATH,
    DEFAULT_SAMPLE_PATH,
    ReleaseSample,
    load_release_sample,
)

DEFAULT_ARTIFACT_DIR = Path("outputs/release_alignment/manual")


def _store(captures: MutableMapping[str, torch.Tensor], key: str, value: torch.Tensor) -> None:
    captures[key] = value.detach()


def _store_diagnostic(
    captures: MutableMapping[str, torch.Tensor], key: str, value: torch.Tensor
) -> None:
    """Keep detailed first-block activations on CPU in their original dtype."""

    captures[key] = value.detach().to(device="cpu")


@contextmanager
def _capture_hooks(
    model: FuXiNowcast, captures: MutableMapping[str, torch.Tensor]
) -> Iterator[None]:
    """Capture convolution outputs that are not exposed by model capture keys."""

    handles = [
        model.decoder.patch_embed.input_proj.register_forward_hook(
            lambda _module, _inputs, output: _store(captures, "patch.conv", output)
        ),
        model.decoder.const_embed.proj.register_forward_hook(
            lambda _module, _inputs, output: _store(captures, "static.conv", output)
        ),
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _capture_first_block_details(
    model: FuXiNowcast, captures: MutableMapping[str, torch.Tensor]
) -> Iterator[None]:
    """Temporarily expose first-block operation boundaries for this diagnostic."""

    block = model.decoder.layers[0].blocks[0]
    attention = block.attn
    prefix = "block.0.0"
    handles = [
        block.adaln[1].register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.adaln", output
            )
        ),
        block.norm1.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.norm1", output
            )
        ),
        attention.register_forward_pre_hook(
            lambda _module, inputs: _store_diagnostic(
                captures, f"{prefix}.attn.modulated", inputs[0]
            )
        ),
        attention.wq.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.q", output
            )
        ),
        attention.wk.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.k", output
            )
        ),
        attention.wv.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.v", output
            )
        ),
        attention.wo.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.attn.projection", output
            )
        ),
        block.norm2.register_forward_pre_hook(
            lambda _module, inputs: _store_diagnostic(
                captures, f"{prefix}.attn.residual", inputs[0]
            )
        ),
        block.norm2.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.norm2", output
            )
        ),
        block.mlp.fc1.register_forward_pre_hook(
            lambda _module, inputs: _store_diagnostic(
                captures, f"{prefix}.mlp.modulated", inputs[0]
            )
        ),
        block.mlp.fc1.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.mlp.fc1", output
            )
        ),
        block.mlp.fc2.register_forward_pre_hook(
            lambda _module, inputs: _store_diagnostic(
                captures, f"{prefix}.mlp.gated", inputs[0]
            )
        ),
        block.mlp.fc2.register_forward_hook(
            lambda _module, _inputs, output: _store_diagnostic(
                captures, f"{prefix}.mlp.fc2", output
            )
        ),
    ]
    attention_instance_attrs = attention.__dict__
    had_apply_rope_override = "_apply_rope" in attention_instance_attrs
    original_apply_rope_override = attention_instance_attrs.get("_apply_rope")
    had_forward_override = "forward" in attention_instance_attrs
    original_forward_override = attention_instance_attrs.get("forward")
    original_apply_rope = attention._apply_rope
    rope_calls = 0

    def capture_rope(values: torch.Tensor) -> torch.Tensor:
        nonlocal rope_calls
        rotated = original_apply_rope(values)
        key = f"{prefix}.{'q' if rope_calls == 0 else 'k'}.rope"
        rope_calls += 1
        _store_diagnostic(captures, key, rotated)
        return rotated

    def capture_attention(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, length, _ = tokens.shape
        if length != height * width:
            raise ValueError("token length does not match spatial dimensions")
        query, key, value = attention._prepare_qkv(tokens)
        scores = query @ key.transpose(-2, -1)
        context = (scores.softmax(dim=-1) @ value).transpose(1, 2).reshape(
            batch, length, attention.attention_dim
        )
        _store_diagnostic(captures, f"{prefix}.attn.context", context)
        return attention.wo(context)

    attention._apply_rope = capture_rope
    attention.forward = capture_attention
    try:
        yield
    finally:
        if had_apply_rope_override:
            attention._apply_rope = original_apply_rope_override
        else:
            del attention._apply_rope
        if had_forward_override:
            attention.forward = original_forward_override
        else:
            del attention.forward
        for handle in handles:
            handle.remove()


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
    with (
        _capture_hooks(model, captures),
        _capture_first_block_details(model, captures),
        torch.inference_mode(),
    ):
        model(sample.history.to(device), step, hour, doy, capture=captures)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return captures


def run_release_layerwise_alignment(
    sample: ReleaseSample | str | Path | None = None,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    *,
    device: torch.device | str | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Run one diagnostic first step and return the complete point report."""

    resolved_device = _resolve_cuda_device(device)
    if sample is None:
        release_sample = load_release_sample(DEFAULT_SAMPLE_PATH, onnx_path=onnx_path)
    elif isinstance(sample, ReleaseSample):
        release_sample = sample
    else:
        release_sample = load_release_sample(sample, onnx_path=onnx_path)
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
