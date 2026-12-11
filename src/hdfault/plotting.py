"""Plot style shared by every figure.

Conventions (PROJECT_PROMPT.md §11): log-scale p axis; mean line with a 95% CI band; the same color per model in
every figure; dashed = float32, solid = int8, bold solid = HDC. Colors are the validated categorical palette of the
dataviz method (fixed slot order; adjacent CVD dE >= 11.8, normal-vision dE >= 20.5); the light slots fall below
3:1 contrast on white, so every figure has a legend and the report tables give the numbers. Ordinal quantities
(D) use one blue ramp, at most 5 steps per panel (adjacent dL >= 0.06).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from .utils import ROOT, ensure_dir  # noqa: E402

# Categorical slots in fixed order (dataviz reference palette, light mode).
MODEL_COLORS: dict[str, str] = {
    "hdc_bin": "#257de0",   # 1 blue
    "nc": "#f47230",        # 2 orange
    "lr": "#00b894",        # 3 aqua
    "svm": "#f2a600",       # 4 yellow
    "mlp": "#ee7fac",       # 5 magenta
    "lda": "#008a17",       # 6 green
    "hdc_int8": "#6a4ce2",  # 7 violet
    "other": "#ec4647",     # 8 red (theory overlays, references)
}
MODEL_LABELS: dict[str, str] = {
    "hdc_bin": "HDC 1-bit", "hdc_int8": "HDC 8-bit", "nc": "Nearest centroid", "lr": "Logistic regression",
    "svm": "Linear SVM", "mlp": "MLP", "lda": "LDA", "rbf_svm": "RBF-SVM",
}
FORMAT_LABELS: dict[str, str] = {"float32": "float32", "int8": "int8", "binary": "1-bit"}

# Ordinal blue ramps (validated with --ordinal): use the ramp whose length matches the number of D values.
BLUE_RAMPS: dict[int, list[str]] = {
    1: ["#257de0"],
    2: ["#519ced", "#0e3d7e"],
    3: ["#84b9f3", "#2370cd", "#0e3d7e"],
    4: ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    5: ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
}

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

LW_NORMAL = 1.5
LW_HDC = 2.6
BAND_ALPHA = 0.12
P0_X = 3e-6          # where p = 0 (clean) is drawn on the log axis
P_TICKS = [P0_X, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.4]
P_TICK_LABELS = ["0", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "0.1", "0.4"]

TEXT_WIDTH_IN = 5.5   # NeurIPS text width


def apply_style() -> None:
    """Global matplotlib settings: sans text in ink colors, hairline solid grid, embedded TrueType fonts."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.dpi": 100,
    })


def line_style(kind: str, fmt: str) -> dict:
    """Line color, style, and width for a model family and storage format."""
    color = MODEL_COLORS.get(kind, MODEL_COLORS["other"])
    if kind.startswith("hdc") and fmt == "binary":
        return {"color": color, "linestyle": "-", "linewidth": LW_HDC}
    if fmt == "float32":
        return {"color": color, "linestyle": (0, (4, 2)), "linewidth": LW_NORMAL}
    return {"color": color, "linestyle": "-", "linewidth": LW_NORMAL}


def model_label(kind: str, fmt: str, D: int | None = None) -> str:
    """Legend text such as 'Logistic regression (int8)' or 'HDC 1-bit (D = 10,000)'."""
    if kind.startswith("hdc"):
        return f"{MODEL_LABELS[kind]} (D = {D:,})" if D is not None else MODEL_LABELS[kind]
    return f"{MODEL_LABELS[kind]} ({FORMAT_LABELS[fmt]})"


def p_to_x(p: Iterable[float]) -> np.ndarray:
    """Map p = 0 to P0_X so the clean point can sit on a log axis."""
    p = np.asarray(list(p), dtype=float)
    return np.where(p == 0, P0_X, p)


def setup_p_axis(ax: plt.Axes, xlabel: str = "Bit-flip probability $p$ (log scale; 0 = no faults)",
                 compact: bool = False) -> None:
    """Log-scale p axis with the clean point at the left and a break mark between 0 and 1e-5.

    ``compact`` shows fewer tick labels (for narrow panels).
    """
    ax.set_xscale("log")
    ax.set_xlim(2e-6, 0.55)
    ticks, labels = (([P0_X, 1e-4, 1e-2, 0.4], ["0", "$10^{-4}$", "$10^{-2}$", "0.4"]) if compact
                     else (P_TICKS, P_TICK_LABELS))
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel)
    # break mark on the x axis between the clean point and 1e-5
    xb = np.sqrt(P0_X * 1e-5)
    trans = ax.get_xaxis_transform()
    for dx in (-0.06, 0.06):
        ax.plot([xb * 10 ** (dx - 0.05), xb * 10 ** (dx + 0.05)], [-0.025, 0.025], transform=trans, color=AXIS,
                lw=0.8, clip_on=False)


def plot_band(ax: plt.Axes, x: np.ndarray, mean: np.ndarray, lo: np.ndarray, hi: np.ndarray, label: str | None,
              style: dict, marker: str | None = None, zorder: int = 2) -> None:
    """Mean line (with optional markers) and a translucent CI band in the same hue."""
    ax.fill_between(x, lo, hi, color=style["color"], alpha=BAND_ALPHA, linewidth=0, zorder=zorder - 1)
    ax.plot(x, mean, label=label, marker=marker, markersize=4 if marker else 0, markeredgecolor="white",
            markeredgewidth=0.8, zorder=zorder, **style)


def save_fig(fig: plt.Figure, name: str, out_dir: Path | None = None) -> list[Path]:
    """Save a figure as vector PDF (report) and 300-dpi PNG (slides), then close it."""
    out_dir = ensure_dir(out_dir or ROOT / "figures")
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    # every legend (inside or outside the axes) must count for the tight bounding box in both formats
    from matplotlib.legend import Legend
    legends = list(fig.legends) + [a for ax in fig.axes for a in ax.get_children() if isinstance(a, Legend)]
    fig.savefig(paths[0], bbox_extra_artists=legends)
    fig.savefig(paths[1], dpi=300, bbox_extra_artists=legends)
    plt.close(fig)
    return paths
