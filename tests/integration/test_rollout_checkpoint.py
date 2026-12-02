from datetime import timezone

import pytest
import torch

from fjnowcast.checkpoint import atomic_torch_save, load_checkpoint, make_checkpoint
from fjnowcast.data.synthetic import make_synthetic_store
from fjnowcast.losses.composite import LossWeights, NowcastLoss
from fjnowcast.models.config import tiny_config
from fjnowcast.models.nowcast import FuXiNowcast
from fjnowcast.rollout import rollout
from fjnowcast.training import build_optimizer, build_scheduler, train_one_micro_step


def test_rollout_uses_all_atmosphere_leads() -> None:
    torch.manual_seed(2026)
    model = FuXiNowcast(tiny_config()).eval()
    store = make_synthetic_store(time_steps=15, spatial_size=64)
    history = torch.cat((store.atmosphere[:3], store.local[:3]), dim=1).unsqueeze(0)
    result = rollout(model, history, store.atmosphere, start_time=store.time[2], steps=1)
    assert result.predictions.shape == (1, 1, 8, 64, 64)
    assert result.target_times[0].tzinfo is timezone.utc


def test_rollout_conditions_use_current_valid_time() -> None:
    class RecordingModel:
        def __init__(self) -> None:
            self.conditions = []

        def __call__(self, history, step, hour, doy, *, return_aux=False):
            self.conditions.append((step.clone(), hour.clone(), doy.clone(), history[:, 0, :70].clone()))
            local = history[:, :, 70:78]
            prediction = local[:, -1:].clone()
            from fjnowcast.models.nowcast import ForecastOutput

            return ForecastOutput(torch.cat((local[:, 1:], prediction), dim=1), prediction[:, :1], None)

    store = make_synthetic_store(time_steps=15, spatial_size=8)
    history = torch.cat((store.atmosphere[:3], store.local[:3]), dim=1).unsqueeze(0)
    model = RecordingModel()
    result = rollout(model, history, store.atmosphere, start_time=store.time[2], steps=6)
    assert result.predictions.shape[1] == 6
    assert [float(item[0]) for item in model.conditions] == list(range(6))
    expected_hours = [(store.time[2].hour + lead) % 24 / 24.0 for lead in range(6)]
    assert [float(item[1]) for item in model.conditions] == pytest.approx(expected_hours)


def test_rollout_matches_official_history_and_future_guidance_layout() -> None:
    class RecordingModel:
        def __init__(self) -> None:
            self.histories = []

        def __call__(self, history, step, hour, doy, *, return_aux=False):
            self.histories.append(history.clone())
            value = float(len(self.histories) - 1)
            prediction = torch.full(
                (history.shape[0], 1, 8, history.shape[-2], history.shape[-1]),
                value,
                dtype=history.dtype,
                device=history.device,
            )
            from fjnowcast.models.nowcast import ForecastOutput

            next_history = torch.cat((history[:, -2:, 70:78], prediction), dim=1)
            return ForecastOutput(next_history, prediction, None)

    store = make_synthetic_store(time_steps=15, spatial_size=8)
    history = torch.cat((store.atmosphere[:3], store.local[:3]), dim=1).unsqueeze(0)
    future = store.atmosphere[3:5].unsqueeze(0)
    model = RecordingModel()
    result = rollout(model, history, future, start_time=store.time[2], steps=2)
    expected_second = torch.cat(
        (
            history[:, -2:],
            torch.cat((future[:, :1], torch.zeros(1, 1, 8, 8, 8)), dim=2),
        ),
        dim=1,
    )
    assert torch.equal(model.histories[0], history)
    assert torch.equal(model.histories[1], expected_second)
    assert result.final_history.shape == (1, 3, 78, 8, 8)
    assert torch.equal(result.final_history[0, -1, :70], future[0, -1])


def test_tiny_one_update_and_checkpoint_restore(tmp_path) -> None:
    torch.manual_seed(2026)
    model = FuXiNowcast(tiny_config())
    store = make_synthetic_store(time_steps=20, spatial_size=64)
    batch = __import__("fjnowcast.data.synthetic", fromlist=["sample_synthetic_batch"]).sample_synthetic_batch(store, step=0)
    criterion = NowcastLoss(LossWeights(lpips=0.0))
    optimizer = build_optimizer(model, {"optimizer": {"lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.0}})
    scheduler = build_scheduler(optimizer, {"optimizer": {"lr": 1e-4, "final_lr": 1e-5, "warmup_steps": 1, "total_steps": 2}})
    values = train_one_micro_step(model, batch, criterion, optimizer)
    scheduler.step()
    payload = make_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        optimizer_step=1,
        micro_step=0,
        epoch=0,
        sampler_state={},
        config={},
        balanced_state=criterion.balanced_state.state_dict(),
        metrics={"total": float(values["total"])},
    )
    path = tmp_path / "checkpoint.pt"
    atomic_torch_save(payload, path)
    restored = FuXiNowcast(tiny_config())
    load_checkpoint(path, model=restored, map_location="cpu")
    assert all(torch.equal(left, right) for left, right in zip(model.parameters(), restored.parameters()))


def test_checkpoint_unwraps_ddp_module_keys_for_single_process_evaluation(tmp_path) -> None:
    class Wrapper(torch.nn.Module):
        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.module = module

    source = torch.nn.Linear(3, 2)
    wrapped = Wrapper(source)
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    payload = make_checkpoint(
        model=wrapped,
        optimizer=optimizer,
        scheduler=None,
        scaler=None,
        optimizer_step=0,
        micro_step=0,
        epoch=0,
        sampler_state={"rank": 0},
        config={},
    )
    assert all(not key.startswith("module.") for key in payload["model"])
    path = tmp_path / "checkpoint.pt"
    atomic_torch_save(payload, path)
    restored = torch.nn.Linear(3, 2)
    load_checkpoint(path, model=restored, map_location="cpu", restore_rng=False)
    assert all(torch.equal(left, right) for left, right in zip(source.parameters(), restored.parameters()))

    legacy = dict(payload)
    legacy["model"] = {f"module.{key}": value for key, value in payload["model"].items()}
    atomic_torch_save(legacy, path)
    load_checkpoint(path, model=restored, map_location="cpu", restore_rng=False)


def test_real_static_fields_are_copied_into_model_const() -> None:
    from fjnowcast.train import _inject_real_static

    model = FuXiNowcast(tiny_config())
    static = torch.arange(2 * 64 * 64, dtype=torch.float32).reshape(2, 64, 64)

    class DatasetWithStatic:
        def __init__(self) -> None:
            self.static = static
            self.static_valid_mask = torch.ones_like(static, dtype=torch.bool)

    _inject_real_static(model, DatasetWithStatic(), torch.device("cpu"))
    assert torch.equal(model.const[0], static.to(model.const.dtype))


def test_validation_metric_aggregation_is_rank_order_independent() -> None:
    from fjnowcast.train import aggregate_validation_metrics, validation_metric_improved

    assert aggregate_validation_metrics([1.0, 3.0]) == pytest.approx(2.0)
    assert aggregate_validation_metrics([None, float("nan"), 2.0]) == pytest.approx(2.0)
    assert aggregate_validation_metrics([None, float("nan")]) is None
    best = None
    for metric in (1.0, None, None, 0.5):
        if validation_metric_improved(metric, best, "min"):
            best = metric
    assert best == 0.5


def test_sample_index_error_envelope_is_decoded_consistently() -> None:
    from fjnowcast.train import _sample_index_from_envelope

    with pytest.raises(RuntimeError, match="stale index"):
        _sample_index_from_envelope({"ok": False, "error": "ValueError: stale index"})
