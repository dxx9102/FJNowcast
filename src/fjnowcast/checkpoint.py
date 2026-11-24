"""Atomic, rank-aware checkpoint state and complete RNG restoration."""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        state["numpy"] = None
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    else:
        state["cuda"] = None
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state.get("numpy") is not None:
        try:
            import numpy as np

            np.random.set_state(state["numpy"])
        except ImportError as exc:
            raise RuntimeError("checkpoint contains NumPy RNG state but NumPy is unavailable") from exc
    if state.get("cuda") is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(payload: Mapping[str, Any], path: str | Path, *, rank: int = 0) -> None:
    """Write a checkpoint via same-directory replace; nonzero ranks do nothing."""

    if rank != 0:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, delete=False)
    temporary.close()
    try:
        torch.save(dict(payload), temporary.name)
        os.replace(temporary.name, destination)
    finally:
        if os.path.exists(temporary.name):
            os.unlink(temporary.name)


def current_git_commit(repo_dir: str | Path | None = None) -> str | None:
    """Return the current commit when the source tree is a Git checkout."""

    directory = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _capture_gradients(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _unwrapped_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the user module for both ordinary and DDP-wrapped models."""

    wrapped = getattr(model, "module", None)
    return wrapped if isinstance(wrapped, torch.nn.Module) else model


def _collect_rank_state(value: Any) -> dict[int, Any]:
    """Gather one rank-local object without requiring nonzero ranks to write."""

    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return {0: value}
    world_size = torch.distributed.get_world_size()
    gathered: list[Any] = [None] * world_size
    torch.distributed.all_gather_object(gathered, value)
    return {index: item for index, item in enumerate(gathered)}


def make_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    optimizer_step: int,
    micro_step: int,
    epoch: int,
    sampler_state: Mapping[str, Any] | None,
    config: Mapping[str, Any],
    balanced_state: Mapping[str, Any] | None = None,
    manifest_hash: str | None = None,
    channel_manifest: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    best_metric: float | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Collect every state needed to resume a deterministic training stream."""

    latest_metrics = dict(metrics) if metrics is not None else None
    base_model = _unwrapped_model(model)
    local_rng = capture_rng_state()
    rank = torch.distributed.get_rank() if torch.distributed.is_available() and torch.distributed.is_initialized() else 0
    rank_rng = _collect_rank_state(local_rng)
    rank_sampler = _collect_rank_state(dict(sampler_state or {}))
    latest_metric = None
    if latest_metrics:
        candidate = latest_metrics.get("validation_metric", latest_metrics.get("total"))
        if isinstance(candidate, (int, float)):
            latest_metric = float(candidate)
    resolved_config = dict(config)
    state = {
        "model": base_model.state_dict(),
        "gradients": _capture_gradients(base_model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "optimizer_step": optimizer_step,
        "micro_step": micro_step,
        "epoch": epoch,
        # Keep rank-zero aliases for older consumers, while retaining every
        # rank's state so each worker can resume its own data/RNG stream.
        "sampler": rank_sampler.get(0 if rank == 0 else rank, dict(sampler_state or {})),
        "samplers": rank_sampler,
        "rng": rank_rng.get(0 if rank == 0 else rank, local_rng),
        "rng_by_rank": rank_rng,
        "balanced_l1": dict(balanced_state or {}),
        "config": resolved_config,
        "resolved_config": resolved_config,
        "git_commit": git_commit if git_commit is not None else current_git_commit(),
        "manifest_hash": manifest_hash,
        "channel_manifest": dict(channel_manifest) if channel_manifest is not None else None,
        "metrics": dict(latest_metrics or {}),
        "latest_metrics": latest_metrics,
        "latest_metric": latest_metric,
        "best_metric": best_metric,
    }
    return state


def save_checkpoint_bundle(
    payload: Mapping[str, Any],
    output_dir: str | Path,
    *,
    optimizer_step: int,
    keep_last: int = 3,
    write_best: bool = False,
    rank: int = 0,
) -> None:
    """Write ``last``, a step checkpoint, and optionally ``best`` atomically.

    Only step-numbered files are rotated.  ``last.pt`` and ``best.pt`` remain
    stable names for job launchers and evaluation scripts.
    """

    if rank != 0:
        return
    if keep_last < 1:
        raise ValueError("keep_last must be positive")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(payload, directory / "last.pt", rank=rank)
    step_path = directory / f"step_{int(optimizer_step):08d}.pt"
    atomic_torch_save(payload, step_path, rank=rank)
    if write_best:
        atomic_torch_save(payload, directory / "best.pt", rank=rank)

    numbered = sorted(directory.glob("step_*.pt"), key=lambda item: item.name)
    for stale in numbered[:-keep_last]:
        if stale.is_file():
            stale.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    restore_rng: bool = True,
    rank: int | None = None,
    map_location: str | torch.device = "cpu",
    expected_manifest_hash: str | None = None,
    expected_channel_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore model/training state and return metadata for the caller."""

    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.6 does not expose weights_only.
        state = torch.load(path, map_location=map_location)
    base_model = _unwrapped_model(model)
    model_state = dict(state["model"])
    # Accept checkpoints written by older DDP runs, which used module.* keys.
    if model_state and all(str(key).startswith("module.") for key in model_state):
        model_state = {str(key)[len("module.") :]: value for key, value in model_state.items()}
    base_model.load_state_dict(model_state, strict=True)
    if expected_manifest_hash is not None and state.get("manifest_hash") != expected_manifest_hash:
        raise ValueError("checkpoint manifest hash does not match the configured input store")
    if expected_channel_manifest is not None and state.get("channel_manifest") != dict(expected_channel_manifest):
        raise ValueError("checkpoint channel manifest does not match the configured input store")
    gradients = state.get("gradients")
    if gradients:
        if gradients and all(str(key).startswith("module.") for key in gradients):
            gradients = {str(key)[len("module.") :]: value for key, value in gradients.items()}
        parameters = dict(base_model.named_parameters())
        unknown = set(gradients) - set(parameters)
        if unknown:
            raise ValueError(f"checkpoint contains gradients for unknown parameters: {sorted(unknown)[:3]}")
        for name, gradient in gradients.items():
            parameters[name].grad = gradient.to(device=parameters[name].device, dtype=parameters[name].dtype)
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if restore_rng:
        rng_state: Any = state.get("rng")
        if rank is not None and isinstance(state.get("rng_by_rank"), Mapping):
            rank_states = state["rng_by_rank"]
            rng_state = rank_states.get(rank, rank_states.get(str(rank), rng_state))
        if rng_state:
            restore_rng_state(rng_state)
    return state


def restore_balanced_state(criterion: torch.nn.Module, checkpoint: Mapping[str, Any]) -> None:
    """Restore Balanced L1 EMA without silently resetting it on resume."""

    balanced = checkpoint.get("balanced_l1")
    state = getattr(criterion, "balanced_state", None)
    if balanced and state is not None:
        state.load_state_dict(dict(balanced), strict=True)
