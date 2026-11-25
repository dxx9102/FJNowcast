from pathlib import Path

import numpy as np
import pytest
import torch

from fjnowcast.models.components import GEGLU, SwiGLU
from fjnowcast.plotting import (
    PAPER_RAIN_BOUNDARIES,
    PAPER_RAIN_COLORS,
    PAPER_RAIN_TICKS,
    default_cr_titles,
    save_cr_comparison_plot,
)
from fjnowcast.release_sample import adapt_release_input, validate_release_times


def test_geglu_uses_exact_gelu_and_keeps_legacy_alias() -> None:
    torch.manual_seed(4)
    layer = GEGLU(3, 5)
    values = torch.randn(2, 7, 3)
    content, gate = layer.fc1(values).chunk(2, dim=-1)
    expected = layer.fc2(content * torch.nn.functional.gelu(gate, approximate="none"))
    assert torch.equal(layer(values), expected)
    assert SwiGLU is GEGLU


def test_release_adapter_scales_atmosphere_tp_by_1000_before_log1p() -> None:
    raw = torch.zeros(2, 78, 2, 3)
    raw[:, 0] = 10.0
    raw[:, 69] = 0.003
    raw[:, 70:] = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1)
    mean = torch.zeros(78)
    std = torch.ones(78)
    adapted = adapt_release_input(raw, mean, std)
    assert torch.allclose(adapted[:, 0], torch.tensor(10.0))
    assert torch.allclose(adapted[:, 69], torch.log1p(torch.tensor(3.0)))
    assert torch.equal(adapted[:, 70:], raw[:, 70:])


def test_paper_color_scale_and_png_generation(tmp_path: Path) -> None:
    assert len(PAPER_RAIN_BOUNDARIES) == len(PAPER_RAIN_COLORS) + 1
    assert PAPER_RAIN_TICKS == (0, 15, 25, 35, 45, 55, 65)
    titles = default_cr_titles()
    assert all(f"T+{lead}" in title for lead, title in enumerate(titles, start=1))
    assert all(f"2025-06-16 {hour:02d}:00 UTC" in title for hour, title in zip(range(10, 16), titles))
    observations = np.zeros((6, 4, 5), dtype=np.float32)
    predictions = np.ones_like(observations) * 30
    output = save_cr_comparison_plot(
        observations,
        predictions,
        np.linspace(36.0, 35.0, 4),
        np.linspace(114.0, 115.0, 5),
        tmp_path / "cr.png",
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
