"""Focused rollout and evaluation metric regressions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch

from fjnowcast.metrics import fractions_skill_score, threshold_metrics
from fjnowcast.models.nowcast import ForecastOutput
from fjnowcast.rollout import rollout


class _DeterministicModel:
    def __init__(self) -> None:
        self.histories: list[torch.Tensor] = []
        self.steps: list[int] = []

    def __call__(
        self,
        history: torch.Tensor,
        step: torch.Tensor,
        hour: torch.Tensor,
        doy: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> ForecastOutput:
        del hour, doy, return_aux
        self.histories.append(history.clone())
        lead = int(step[0].item())
        self.steps.append(lead)
        prediction = torch.full(
            (history.shape[0], 1, 8, history.shape[-2], history.shape[-1]),
            float(lead + 1),
            dtype=history.dtype,
            device=history.device,
        )
        next_history = torch.cat((history[:, -2:, 70:78], prediction), dim=1)
        return ForecastOutput(next_history=next_history, prediction=prediction, tp_logits=None)


@pytest.mark.parametrize("steps", [1, 6, 12])
def test_rollout_exact_leads_and_final_prediction(steps: int) -> None:
    height = width = 4
    history = torch.zeros((1, 3, 78, height, width), dtype=torch.float32)
    future_atmosphere = torch.arange(steps * 70 * height * width, dtype=torch.float32).reshape(
        steps, 70, height, width
    )
    model = _DeterministicModel()
    result = rollout(
        model,
        history,
        future_atmosphere,
        start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        steps=steps,
    )

    assert result.predictions.shape == (1, steps, 8, height, width)
    assert model.steps == list(range(steps))
    assert torch.equal(result.final_history[:, :, 70:, :, :][:, -1], result.predictions[:, -1])
    assert torch.equal(result.final_history[0, -1, :70], future_atmosphere[steps - 1])
    for lead in range(1, steps):
        assert torch.equal(model.histories[lead][0, -1, :70], future_atmosphere[lead - 1])


def test_rollout_rejects_insufficient_future_guidance() -> None:
    history = torch.zeros((1, 3, 78, 4, 4), dtype=torch.float32)
    atmosphere = torch.zeros((4, 70, 4, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="does not cover"):
        rollout(
            _DeterministicModel(),
            history,
            atmosphere,
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            steps=6,
        )


def test_threshold_metrics_zero_denominators_and_bias_ratio() -> None:
    prediction = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    target = torch.zeros_like(prediction)
    values = threshold_metrics(prediction, target, 1.0)
    assert values["BIAS"] == 0.0
    assert values["false_alarms"] == 1.0
    empty = threshold_metrics(torch.zeros_like(prediction), target, 1.0)
    assert {name: empty[name] for name in ("CSI", "POD", "FAR", "BIAS")} == {
        "CSI": 0.0,
        "POD": 0.0,
        "FAR": 0.0,
        "BIAS": 0.0,
    }


def test_metrics_accept_batch_station_and_valid_masks() -> None:
    prediction = torch.tensor(
        [[[[2.0, 0.0], [2.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]], dtype=torch.float32
    )
    target = torch.tensor(
        [[[[2.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]], dtype=torch.float32
    )
    station_mask = torch.tensor([[[True, False], [True, False]]])
    valid_mask = torch.tensor([[True, True], [False, False]])
    values = threshold_metrics(
        prediction,
        target,
        1.0,
        station_mask=station_mask,
        valid_mask=valid_mask,
    )
    assert values["hits"] == 1.0
    assert values["false_alarms"] == 0.0
    assert values["misses"] == 0.0
    assert fractions_skill_score(
        prediction,
        target,
        1.0,
        3,
        station_mask=station_mask,
        valid_mask=valid_mask,
    ) == pytest.approx(1.0)


def test_fss_normalizes_by_valid_neighbourhood_points() -> None:
    prediction = torch.zeros(3, 3)
    target = torch.zeros(3, 3)
    prediction[1, 1] = 1.0
    target[1, 2] = 1.0
    valid = torch.ones(3, 3, dtype=torch.bool)
    valid[0, 0] = False
    score = fractions_skill_score(prediction, target, 0.5, 3, valid_mask=valid)
    numerator = 0.0
    denominator = 0.0
    for row in range(3):
        for column in range(3):
            points = [
                (candidate_row, candidate_column)
                for candidate_row in range(max(0, row - 1), min(3, row + 2))
                for candidate_column in range(max(0, column - 1), min(3, column + 2))
                if valid[candidate_row, candidate_column]
            ]
            if not points:
                continue
            predicted_fraction = sum(bool(prediction[point] >= 0.5) for point in points) / len(points)
            target_fraction = sum(bool(target[point] >= 0.5) for point in points) / len(points)
            numerator += (predicted_fraction - target_fraction) ** 2
            denominator += predicted_fraction**2 + target_fraction**2
    assert score == pytest.approx(1.0 - numerator / denominator)
    # Invalid points must not count as empty event area or alter the score when
    # both fields agree on every valid point.
    assert fractions_skill_score(prediction, prediction, 0.5, 3, valid_mask=valid) == pytest.approx(1.0)
    assert fractions_skill_score(prediction, target, 0.5, 3, valid_mask=torch.zeros_like(valid)) == 0.0


@pytest.mark.parametrize(
    ("alignment_result", "expected_skipped"),
    [
        ({"skipped": True, "reason": "onnxruntime is not installed"}, True),
        ({"skipped": False, "allclose": True}, False),
    ],
)
def test_evaluate_onnx_orchestration_is_stable_with_or_without_ort(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    alignment_result: dict[str, object],
    expected_skipped: bool,
) -> None:
    from fjnowcast import evaluate

    path = tmp_path / "small.onnx"
    path.write_bytes(b"placeholder")
    calls: list[Path] = []

    def fake_alignment(model, onnx_path, inputs, **kwargs):
        del model, inputs, kwargs
        calls.append(Path(onnx_path))
        return dict(alignment_result)

    monkeypatch.setattr(evaluate, "run_alignment", fake_alignment)
    report = evaluate._alignment_report(
        {"onnx_alignment": "auto", "paths": {"onnx": str(path)}},
        model=object(),
        model_name="tiny",
        device=torch.device("cpu"),
        history=torch.zeros((1, 3, 78, 4, 4), dtype=torch.float32),
        start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    assert report["skipped"] is expected_skipped
    assert calls == [path]
