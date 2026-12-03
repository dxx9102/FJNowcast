from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

import fjnowcast.release_sample as release_sample_module
from fjnowcast.models import FuXiNowcast, tiny_config
from fjnowcast.models.components import GEGLU, TSP, SwiGLU
from fjnowcast.models.nowcast import ForecastOutput
from fjnowcast.plotting import (
    PAPER_RAIN_BOUNDARIES,
    PAPER_RAIN_COLORS,
    PAPER_RAIN_TICKS,
    default_cr_titles,
    save_cr_comparison_plot,
)
from fjnowcast.release_sample import adapt_release_input, validate_release_times
from fjnowcast.rollout import rollout


def test_geglu_uses_exact_gelu_and_keeps_legacy_alias() -> None:
    torch.manual_seed(4)
    layer = GEGLU(3, 5)
    values = torch.randn(2, 7, 3)
    content, gate = layer.fc1(values).chunk(2, dim=-1)
    expected = layer.fc2(content * torch.nn.functional.gelu(gate, approximate="none"))
    assert torch.equal(layer(values), expected)
    assert SwiGLU is GEGLU


def _tsp_onnx_reference(local: torch.Tensor, *, inclusive: bool = False) -> torch.Tensor:
    thresholds = local.new_tensor((0.30857143, 0.27, 0.5714285969734192, 0.05)).reshape(1, 4, 1, 1)
    selected = local[:, 4:8]
    active_mask = selected >= thresholds if inclusive else selected > thresholds
    active = torch.where(active_mask, selected, torch.zeros_like(selected))
    offsets = torch.arange(15, dtype=local.dtype, device=local.device) - 7
    distances = torch.sqrt(offsets[:, None].square() + offsets[None, :].square())
    radial_kernel = (1.0 / (1.0 + distances))[None, None].expand(4, 1, 15, 15)
    response = torch.nn.functional.conv2d(active, radial_kernel, padding=7, groups=4)
    weight = response / (response.amax(dim=(-2, -1), keepdim=True) + 1e-6)
    maximum = selected.amax(dim=(-2, -1), keepdim=True)
    return selected * (1.0 - weight) + maximum * weight


def test_tsp_matches_release_onnx_formula_and_keeps_kernel_out_of_state_dict() -> None:
    torch.manual_seed(19)
    local = torch.rand((2, 8, 9, 11), dtype=torch.float32, device="cpu")
    first_threshold = local.new_tensor(0.30857143)
    local[0, 4, 4, 4] = first_threshold
    local[0, 4, 4, 5] = torch.nextafter(first_threshold, torch.tensor(float("inf")))
    tsp = TSP()

    kernel = tsp.radial_kernel[0, 0]
    assert kernel[7, 7].item() == 1.0
    assert kernel[7, 8].item() == 0.5
    assert kernel[7, 0].item() == 0.125
    assert torch.isclose(kernel[0, 0], torch.tensor(1.0 / (1.0 + 98**0.5)), atol=1e-8)
    torch.testing.assert_close(tsp(local), _tsp_onnx_reference(local))
    assert not torch.equal(_tsp_onnx_reference(local), _tsp_onnx_reference(local, inclusive=True))
    assert "radial_kernel" not in tsp.state_dict()
    model = FuXiNowcast(tiny_config())
    assert not any(key.startswith("decoder.tsp.") for key in model.state_dict())


def test_tsp_cr_40_dbz_threshold_boundary_and_neighborhood() -> None:
    threshold = 0.5714285969734192
    assert TSP.thresholds[2] == threshold
    tsp = TSP().eval()
    fields = torch.zeros((1, 8, 17, 17), dtype=torch.float32, device="cpu")
    cr = fields[:, 6]
    cr[0, 8, 8] = threshold
    torch.testing.assert_close(tsp(fields), _tsp_onnx_reference(fields))
    assert tsp(fields)[0, 2, 8, 8] == threshold

    cr[0, 8, 8] = torch.nextafter(torch.tensor(threshold), torch.tensor(float("-inf")))
    assert tsp(fields)[0, 2, 8, 8] == cr[0, 8, 8]
    cr[0, 8, 8] = torch.nextafter(torch.tensor(threshold), torch.tensor(float("inf")))
    assert tsp(fields)[0, 2, 8, 9] > 0

    cr.zero_()
    cr[0, 8, 9] = torch.nextafter(torch.tensor(threshold), torch.tensor(float("-inf")))
    cr[0, 8, 10] = torch.nextafter(torch.tensor(threshold), torch.tensor(float("inf")))
    torch.testing.assert_close(tsp(fields), _tsp_onnx_reference(fields))
    assert tsp(fields)[0, 2, 8, 11] > 0

    local_pixel = fields.clone()
    local_pixel[0, 6, 8, 8] = 42.0 / 70.0
    with_pixel = tsp(local_pixel)
    without_pixel = tsp(torch.zeros_like(fields))
    torch.testing.assert_close(with_pixel, _tsp_onnx_reference(local_pixel))
    assert with_pixel[0, 2, 8, 9] > without_pixel[0, 2, 8, 9]


def test_release_adapter_uses_mm_tp_and_preserves_physical_local_fields() -> None:
    raw = torch.zeros(2, 78, 2, 3)
    raw[:, 0] = 10.0
    raw[:, 69] = 0.003
    raw[:, 70:] = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1)
    mean = torch.zeros(78)
    std = torch.ones(78)
    adapted = adapt_release_input(raw, mean, std)
    assert torch.allclose(adapted[:, 0], torch.tensor(10.0))
    assert torch.allclose(adapted[:, 69], torch.log(torch.tensor(1.003)))
    assert torch.equal(adapted[:, 70:], raw[:, 70:])


def test_release_adapter_matches_graph_nan_inf_and_clip_semantics() -> None:
    raw = torch.zeros((1, 78, 1, 5), dtype=torch.float32)
    raw[:, 69, 0] = torch.tensor([-1.0, 0.0, 0.001, float("inf"), float("nan")])
    raw[:, 0, 0, 0] = float("nan")
    raw[:, 1, 0, 0] = float("inf")
    adapted = adapt_release_input(raw, torch.zeros(78), torch.ones(78))
    expected_tp = torch.tensor([0.0, 0.0, torch.log(torch.tensor(1.001)).item(), release_sample_module.ONNX_CLIP_LIMIT, 0.0])
    torch.testing.assert_close(adapted[0, 69, 0], expected_tp)
    assert adapted[0, 0, 0, 0] == 0
    assert adapted[0, 1, 0, 0] == torch.tensor(release_sample_module.ONNX_CLIP_LIMIT)


def test_named_release_statistics_use_explicit_initializer_names(monkeypatch: pytest.MonkeyPatch) -> None:
    names: list[str] = []

    def extract(_path, requested):
        names.extend(requested)
        return {requested[0]: np.zeros((1, 1, 78, 1, 1)), requested[1]: np.ones((1, 1, 78, 1, 1))}

    monkeypatch.setattr(release_sample_module, "extract_named_initializers", extract)
    mean, std = release_sample_module.load_release_statistics("model.onnx")
    assert names == ["v96583", "v96585"]
    assert mean.shape == std.shape == (78,)


def test_paper_color_scale_and_png_generation(tmp_path: Path) -> None:
    assert len(PAPER_RAIN_BOUNDARIES) == len(PAPER_RAIN_COLORS) + 1
    assert PAPER_RAIN_TICKS == (0, 15, 25, 35, 45, 55, 65)
    titles = default_cr_titles()
    assert all(f"T+{lead}" in title for lead, title in enumerate(titles, start=1))
    assert all(f"2025-06-16 {hour:02d}:00 UTC" in title for hour, title in zip(range(10, 16), titles))
    reference = np.zeros((6, 4, 5), dtype=np.float32)
    predictions = np.ones_like(reference) * 30
    output = save_cr_comparison_plot(
        reference,
        predictions,
        np.linspace(36.0, 35.0, 4),
        np.linspace(114.0, 115.0, 5),
        tmp_path / "cr.png",
        reference_label="ONNX",
        prediction_label="PyTorch",
    )
    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_uses_both_colorbar_extensions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import matplotlib.figure

    captured: dict[str, str] = {}
    original = matplotlib.figure.Figure.colorbar

    def capture(self, mappable, *args, **kwargs):
        captured["extend"] = kwargs["extend"]
        return original(self, mappable, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "colorbar", capture)
    values = np.zeros((6, 2, 2), dtype=np.float32)
    save_cr_comparison_plot(values, values, [1.0, 0.0], [2.0, 3.0], tmp_path / "colorbar.png")
    assert captured["extend"] == "both"


def test_release_sample_time_validation() -> None:
    values = np.array([f"2025-06-16T{hour:02d}:00:00" for hour in range(7, 16)], dtype="datetime64[s]")
    validated = validate_release_times(values)
    assert validated[0].isoformat() == "2025-06-16T07:00:00+00:00"
    with pytest.raises(ValueError, match="hourly UTC"):
        validate_release_times(values + np.timedelta64(1, "h"))


def test_release_sample_session_keeps_default_graph_optimization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}
    sentinel = object()

    def create_session(
        onnx_path: str | Path,
        *,
        purpose: str,
        preserve_intermediates: bool = False,
    ) -> object:
        captured["onnx_path"] = onnx_path
        captured["purpose"] = purpose
        captured["preserve_intermediates"] = preserve_intermediates
        return sentinel

    monkeypatch.setattr(release_sample_module, "create_onnx_cuda_session", create_session)
    onnx_path = tmp_path / "model.onnx"
    session = release_sample_module._cuda_ort_session(onnx_path)

    assert session is sentinel
    assert captured == {
        "onnx_path": onnx_path,
        "purpose": "release integration",
        "preserve_intermediates": False,
    }


def test_onnx_rollout_updates_future_atmosphere_and_step_conditions() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.calls: list[dict[str, np.ndarray]] = []

        def run(self, output_names: list[str], values: dict[str, np.ndarray]):
            assert output_names == ["forecast", "history"]
            self.calls.append({key: value.copy() for key, value in values.items()})
            step = int(values["step"][0])
            prediction = np.full((1, 1, 8, 2, 3), float(step + 1), dtype=np.float32)
            next_history = np.full((1, 3, 8, 2, 3), float(step + 10), dtype=np.float32)
            return prediction, next_history

    local_history = np.zeros((1, 3, 8, 2, 3), dtype=np.float32)
    local_history[:, 0] = 1.0
    local_history[:, 1] = 2.0
    local_history[:, 2] = 3.0
    atmosphere_window = np.zeros((1, 5, 70, 2, 3), dtype=np.float32)
    for frame in range(5):
        atmosphere_window[:, frame] = 100.0 + frame
    session = FakeSession()

    predictions, next_history = release_sample_module._run_onnx_rollout_session(
        session,
        local_history,
        atmosphere_window,
        start_time=datetime(2025, 6, 16, 23, tzinfo=timezone.utc),
        steps=3,
    )

    assert predictions.shape == (1, 3, 8, 2, 3)
    np.testing.assert_array_equal(predictions[:, :, 0, 0, 0], [[1.0, 2.0, 3.0]])
    assert next_history.shape == (1, 3, 8, 2, 3)
    assert len(session.calls) == 3
    np.testing.assert_array_equal(
        np.stack([call["step"] for call in session.calls]), [[0.0], [1.0], [2.0]]
    )
    np.testing.assert_allclose(
        np.stack([call["hour"] for call in session.calls]),
        [[23.0 / 24.0], [0.0], [1.0 / 24.0]],
    )
    np.testing.assert_allclose(
        np.stack([call["doy"] for call in session.calls]),
        [[167.0 / 365.0], [168.0 / 365.0], [168.0 / 365.0]],
    )

    np.testing.assert_array_equal(session.calls[0]["input"][:, :, :70], atmosphere_window[:, :3])
    np.testing.assert_array_equal(session.calls[0]["input"][:, :, 70:], local_history)
    for step in (1, 2):
        np.testing.assert_array_equal(
            session.calls[step]["input"][:, :, :70], atmosphere_window[:, step : step + 3]
        )
        np.testing.assert_array_equal(
            session.calls[step]["input"][:, :, 70:],
            np.full((1, 3, 8, 2, 3), float(step + 9), dtype=np.float32),
        )


def test_rollout_uses_model_returned_history_without_reconstructing_it() -> None:
    class HistoryModel(torch.nn.Module):
        def forward(self, history, *_args, **_kwargs):
            batch, _, _, height, width = history.shape
            prediction = history.new_full((batch, 1, 8, height, width), 9.0)
            next_history = history.new_full((batch, 3, 8, height, width), 4.0)
            return ForecastOutput(next_history=next_history, prediction=prediction, tp_logits=None)

    history = torch.zeros((1, 3, 78, 2, 3), dtype=torch.float32)
    atmosphere = torch.zeros((1, 1, 70, 2, 3), dtype=torch.float32)
    result = rollout(
        HistoryModel(),
        history,
        atmosphere,
        start_time=datetime(2025, 6, 16, 9, tzinfo=timezone.utc),
        steps=1,
    )
    assert torch.all(result.final_history[:, :, 70:] == 4.0)
    assert torch.all(result.first_next_history == 4.0)
