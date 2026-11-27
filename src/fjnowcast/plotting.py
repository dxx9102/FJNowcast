"""Small plotting primitives used by the official release-sample check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

PAPER_RAIN_BOUNDARIES: tuple[float, ...] = (0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70)
PAPER_RAIN_COLORS: tuple[str, ...] = (
    "#FFFFFF",
    "#1E90FF",
    "#01F509",
    "#00A433",
    "#008001",
    "#FFFF00",
    "#FEDC01",
    "#FEA500",
    "#FE0000",
    "#B22222",
    "#8B0101",
    "#FF00FE",
    "#8A008B",
)
PAPER_RAIN_TICKS: tuple[float, ...] = (0, 15, 25, 35, 45, 55, 65)


def default_cr_titles() -> tuple[str, ...]:
    """Return lead labels with both forecast lead and valid UTC time."""

    return tuple(
        f"T+{lead} | 2025-06-16 {hour:02d}:00 UTC"
        for lead, hour in enumerate(range(10, 16), start=1)
    )


def paper_rain_norm():
    """Return the paper's discrete dBZ colormap and boundary norm."""

    try:
        from matplotlib.colors import BoundaryNorm, ListedColormap
    except ImportError as exc:
        raise RuntimeError("plotting requires matplotlib; install the release extra") from exc
    cmap = ListedColormap(PAPER_RAIN_COLORS, name="fjnowcast_paper_rain")
    cmap.set_under(PAPER_RAIN_COLORS[0])
    cmap.set_over(PAPER_RAIN_COLORS[-1])
    return cmap, BoundaryNorm(PAPER_RAIN_BOUNDARIES, cmap.N, clip=False)


def save_cr_comparison_plot(
    reference: np.ndarray,
    predictions: np.ndarray,
    lat: Sequence[float],
    lon: Sequence[float],
    path: str | Path,
    *,
    reference_label: str = "Reference",
    prediction_label: str = "Prediction",
    titles: Sequence[str] | None = None,
) -> Path:
    """Save a 2x6 reference-versus-predicted CR panel using lat/lon coordinates."""

    reference = np.asarray(reference)
    predictions = np.asarray(predictions)
    if reference.shape != predictions.shape or reference.ndim != 3 or reference.shape[0] != 6:
        raise ValueError("reference and predictions must both have shape [6,H,W]")
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    if reference.shape[-2:] != (lat.size, lon.size):
        raise ValueError("CR arrays and lat/lon coordinates have incompatible shapes")
    if titles is None:
        titles = default_cr_titles()
    if len(titles) != 6:
        raise ValueError("titles must contain six lead labels")
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("plotting requires matplotlib; install the release extra") from exc
    # The release check runs unattended on CI and servers without a display.

    cmap, norm = paper_rain_norm()
    figure, axes = plt.subplots(2, 6, figsize=(18, 6), sharex=True, sharey=True, constrained_layout=True)
    longitude, latitude = np.meshgrid(lon, lat)
    mesh = None
    for lead, title in enumerate(titles):
        mesh = axes[0, lead].pcolormesh(
            longitude, latitude, reference[lead], cmap=cmap, norm=norm, shading="auto"
        )
        axes[0, lead].set_title(str(title), fontsize=9)
        axes[1, lead].pcolormesh(longitude, latitude, predictions[lead], cmap=cmap, norm=norm, shading="auto")
        axes[0, lead].set_xlabel(reference_label if lead == 0 else "")
        axes[1, lead].set_xlabel(prediction_label if lead == 0 else "")
    axes[0, 0].set_ylabel("CR (dBZ)")
    axes[1, 0].set_ylabel("CR (dBZ)")
    figure.colorbar(mesh, ax=axes, ticks=PAPER_RAIN_TICKS, extend="both", label="Reflectivity (dBZ)")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return output


__all__ = [
    "PAPER_RAIN_BOUNDARIES",
    "PAPER_RAIN_COLORS",
    "PAPER_RAIN_TICKS",
    "default_cr_titles",
    "paper_rain_norm",
    "save_cr_comparison_plot",
]
