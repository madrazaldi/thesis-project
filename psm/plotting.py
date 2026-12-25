"""Shared matplotlib/seaborn styling — matches `eda/eda_causalog.py`."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import seaborn as sns

from .config import FIGURE_DPI, RISKY_COLOR, SAFE_COLOR

ROUTE_ORDER = ["Safe route", "Risky route"]
ROUTE_PALETTE = {
    0: SAFE_COLOR,
    1: RISKY_COLOR,
    "Safe route": SAFE_COLOR,
    "Risky route": RISKY_COLOR,
}


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=0.95)
    plt.rcParams.update(
        {
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "font.family": "DejaVu Sans",
        }
    )


def _decimal_comma(value: float, _pos: int | None = None) -> str:
    # Typographic minus (U+2212) rather than a hyphen for negative ticks.
    return f"{value:g}".replace(".", ",").replace("-", "\u2212")


def use_decimal_comma(fig: plt.Figure) -> None:
    """Render numeric tick labels with a decimal comma (DIKE 2025, 1.6.5 item 2).

    Only axes whose major formatter is still a ScalarFormatter are changed, so
    categorical axes (fixed string labels, e.g. covariate names) are untouched.
    """
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(_decimal_comma))


def save_figure(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_decimal_comma(fig)
    fig.savefig(
        out_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )
    plt.close(fig)
    return out_path
