"""Optimizer, precision, and one-step training utilities."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel

from fjnowcast.data.schema import NowcastBatch
from fjnowcast.losses.composite import NowcastLoss
from fjnowcast.models.nowcast import FuXiNowcast


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    precision: str
    distributed: bool


def resolve_device(requested: str, *, full_model: bool = False) -> DeviceInfo:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank_value = os.environ.get("LOCAL_RANK")
    local_rank = int(local_rank_value or "0")
    has_local_rank = local_rank_value is not None
    if local_rank < 0:
        raise ValueError("LOCAL_RANK must be non-negative")
    if requested == "auto":
        if torch.cuda.is_available():
            selected = local_rank if (world_size > 1 or has_local_rank) else torch.cuda.current_device()
            device = torch.device("cuda", selected)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(requested)
        if device.type == "cuda" and device.index is None:
            selected = local_rank if (world_size > 1 or has_local_rank) else torch.cuda.current_device()
            device = torch.device("cuda", selected)
    if full_model and device.type != "cuda":
        raise RuntimeError("full configuration requires a CUDA-capable device; use tiny for CPU validation")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested but is unavailable")
    if device.type == "cuda":
        device_index = int(device.index if device.index is not None else 0)
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device_index} is unavailable; "
                f"visible device count is {torch.cuda.device_count()}"
            )
        torch.cuda.set_device(device_index)
    distributed = world_size > 1
    return DeviceInfo(device, "fp32", distributed)


def choose_precision(requested: str, device: torch.device) -> str:
    if requested not in {"bf16", "fp16", "fp32"}:
        raise ValueError("precision must be bf16, fp16, or fp32")
    if requested in {"bf16", "fp16"} and device.type != "cuda":
        return "fp32"
    if requested == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return "fp16"
    return requested


def build_optimizer(model: torch.nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    values = config.get("optimizer", config)
    name = str(values.get("name", "AdamW"))
    if name != "AdamW":
        raise ValueError("only AdamW is supported by the documented training configuration")
    betas = tuple(float(value) for value in values.get("betas", (0.9, 0.95)))
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(values.get("lr", 2.5e-4)),
        betas=betas,
        weight_decay=float(values.get("weight_decay", 0.1)),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, config: Mapping[str, Any]) -> torch.optim.lr_scheduler.LambdaLR:
    values = config.get("optimizer", config)
    warmup = int(values.get("warmup_steps", 600))
    total = int(values.get("total_steps", 30000))
    initial_lr = float(values.get("lr", 2.5e-4))
    final_ratio = float(values.get("final_lr", 5e-6)) / initial_lr

    def schedule(step: int) -> float:
        if step < warmup:
            return max(step + 1, 1) / max(warmup, 1)
        progress = min(max((step - warmup) / max(total - warmup - 1, 1), 0.0), 1.0)
        return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def autocast_context(precision: str, device: torch.device):
    enabled = precision in {"bf16", "fp16"} and device.type == "cuda"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def make_scaler(precision: str, device: torch.device) -> Any:
    if precision != "fp16" or device.type != "cuda":
        return None
    return torch.amp.GradScaler("cuda")


def train_one_micro_step(
    model: FuXiNowcast,
    batch: NowcastBatch,
    criterion: NowcastLoss,
    optimizer: torch.optim.Optimizer,
    *,
    scaler: Any = None,
    precision: str = "fp32",
    accumulation: int = 1,
    micro_step: int = 0,
) -> dict[str, torch.Tensor]:
    """Run one micro-step and update the optimizer at the accumulation boundary."""

    if accumulation < 1 or not 0 <= micro_step < accumulation:
        raise ValueError("micro_step must be within the configured accumulation range")
    device = batch.history.device
    with autocast_context(precision, device):
        output = model(batch.history, batch.step, batch.hour, batch.doy, return_aux=True)
        values = criterion(output.prediction, batch.target, output.tp_logits, batch.tp_class, batch.valid_mask)
        loss = values["total"] / accumulation
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    if (micro_step + 1) % accumulation == 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return values


def wrap_distributed(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return model
    if device.type != "cuda":
        raise RuntimeError("multi-process DDP requires CUDA for this reproduction")
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    return DistributedDataParallel(model, device_ids=[device_index])


def init_distributed(device: torch.device) -> bool:
    """Initialize torch.distributed when launched by torchrun."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False
    if torch.distributed.is_initialized():
        return True
    backend = "nccl" if device.type == "cuda" else "gloo"
    if backend == "nccl":
        if device.index is None:
            raise RuntimeError("NCCL distributed training requires a resolved CUDA device index")
        torch.cuda.set_device(device.index)
    torch.distributed.init_process_group(backend=backend)
    return True
