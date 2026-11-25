"""Autoregressive rollout with explicit atmosphere lead alignment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import torch

from fjnowcast.models.nowcast import ForecastOutput, FuXiNowcast


@dataclass
class RolloutResult:
    predictions: torch.Tensor
    final_history: torch.Tensor
    target_times: tuple[datetime, ...]


def _as_atmosphere_batch(atmosphere: torch.Tensor, batch: int) -> torch.Tensor:
    if atmosphere.ndim == 4:
        atmosphere = atmosphere.unsqueeze(0)
    if atmosphere.ndim != 5 or atmosphere.shape[0] not in {1, batch} or atmosphere.shape[2] != 70:
        raise ValueError("atmosphere must have shape [B,T,70,H,W] or [T,70,H,W]")
    if atmosphere.shape[0] == 1 and batch > 1:
        atmosphere = atmosphere.expand(batch, -1, -1, -1, -1)
    return atmosphere


def _next_local_history(
    output: ForecastOutput,
    current_full: torch.Tensor,
    *,
    batch: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Return a complete three-frame local history ending at prediction.

    ``FuXiNowcast.next_history`` is the authoritative local rolling state.
    A small compatibility fallback keeps the previous two local frames from
    the complete input if a test/dummy model returns a stale next-history
    prefix; the final frame is always replaced by the current prediction.
    """

    expected = (batch, 3, 8, height, width)
    if output.next_history.shape != expected:
        raise ValueError(
            "model next_history must have shape [B,3,8,H,W], "
            f"got {tuple(output.next_history.shape)}"
        )
    if output.next_history.dtype != torch.float32:
        raise TypeError("model next_history must use torch.float32")
    if output.next_history.device != current_full.device:
        raise ValueError("model next_history must be on the same device as history")
    previous_local = output.next_history[:, :-1]
    complete_previous = current_full[:, -2:, 70:78]
    if not torch.allclose(previous_local, complete_previous, rtol=1e-5, atol=1e-6):
        previous_local = complete_previous
    return torch.cat((previous_local, output.prediction[:, 0:1]), dim=1)


def rollout(
    model: FuXiNowcast,
    history: torch.Tensor,
    atmosphere: torch.Tensor,
    *,
    start_time: datetime,
    steps: int,
) -> RolloutResult:
    """Run autoregressive inference with one future atmosphere frame per lead.

    ``history`` is the complete physical-valued three-frame input ending at
    ``start_time``.  ``atmosphere`` is future guidance indexed from
    ``start_time + 1h`` and must contain at least ``steps`` frames.  The first
    model call receives ``history`` unchanged, matching the published inference
    script.  After every prediction, including the final one, the corresponding
    future atmosphere frame is appended so ``final_history`` is a genuine
    complete three-frame state.
    """

    if steps < 1:
        raise ValueError("rollout steps must be positive")
    if history.ndim != 5 or history.shape[1:2] != (3,) or history.shape[2] != 78:
        raise ValueError("history must have shape [B,3,78,H,W]")
    if history.dtype != torch.float32 or atmosphere.dtype != torch.float32:
        raise TypeError("history and atmosphere must use torch.float32")
    batch, _, _, height, width = history.shape
    atmosphere = _as_atmosphere_batch(atmosphere, batch)
    if atmosphere.shape[1] < steps:
        raise ValueError("atmosphere sequence does not cover future guidance for all rollout leads")
    if atmosphere.shape[-2:] != (height, width):
        raise ValueError("atmosphere and history spatial dimensions must match")
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)

    current_full = history
    final_history = history
    predictions = []
    target_times = []
    with torch.no_grad():
        for lead in range(steps):
            condition_time = start_time + timedelta(hours=lead)
            target_time = condition_time + timedelta(hours=1)
            step = torch.full((batch,), float(lead), device=history.device, dtype=torch.float32)
            hour = torch.full(
                (batch,), condition_time.hour / 24.0, device=history.device, dtype=torch.float32
            )
            day = min(condition_time.timetuple().tm_yday, 365) / 365.0
            doy = torch.full((batch,), day, device=history.device, dtype=torch.float32)
            output: ForecastOutput = model(current_full, step, hour, doy, return_aux=False)
            if output.prediction.shape != (batch, 1, 8, height, width):
                raise ValueError("model prediction must have shape [B,1,8,H,W]")
            if output.prediction.dtype != torch.float32:
                raise TypeError("model prediction must use torch.float32")
            if output.prediction.device != history.device:
                raise ValueError("model prediction must be on the same device as history")
            next_local = _next_local_history(
                output,
                current_full,
                batch=batch,
                height=height,
                width=width,
            )
            predictions.append(output.prediction[:, 0])
            # Future guidance is commonly kept on CPU for a full 12-step
            # rollout.  Transfer only the frame consumed by this lead; the
            # historical same-device path remains unchanged.
            future_atmosphere = atmosphere[:, lead : lead + 1].to(history.device)
            # Keep the previous two atmosphere frames and append the official
            # future guidance for the prediction time.  Updating this on the
            # final lead makes final_history semantically complete as well.
            next_atmosphere = torch.cat((current_full[:, -2:, :70], future_atmosphere), dim=1)
            current_full = torch.cat((next_atmosphere, next_local), dim=2)
            final_history = current_full
            target_times.append(target_time)

    return RolloutResult(torch.stack(predictions, dim=1), final_history, tuple(target_times))
