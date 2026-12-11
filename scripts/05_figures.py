"""Make every figure from saved results (no model is fit and the test set is never read here).

Writes figures/F*.pdf (vector, for the report) and figures/F*.png (300 dpi, for the slides).
Usage: python scripts/05_figures.py [--debug]   (--debug reads results/debug/* and writes figures/debug/)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from hdfault.data import SHORT_NAMES  # noqa: E402
from hdfault.plotting import (AXIS, BLUE_RAMPS, GRID, INK, INK_2, LW_HDC, LW_NORMAL, MODEL_COLORS,  # noqa: E402
                              MODEL_LABELS, TEXT_WIDTH_IN, apply_style, line_style, p_to_x, plot_band, save_fig,
                              setup_p_axis)
from hdfault.utils import ROOT, ensure_dir, load_json, record_runtime, timer  # noqa: E402

BASE = ["nc", "lda", "lr", "svm", "mlp"]
FAULT_RED = MODEL_COLORS["other"]
DOTTED = (0, (1, 1.6))


class Ctx:
    """Paths, selections, and the fixed D -> color mapping."""

    def __init__(self, debug: bool):
        r = ROOT / "results"
        self.tuning = r / "tuning"
        self.final = r / ("debug" if debug else "final")
        self.faults = r / ("debug/faults" if debug else "faults")
        self.extras = r / ("debug/extras" if debug else "extras")
        self.out = ensure_dir(ROOT / "figures" / ("debug" if debug else ""))
        self.sel = load_json(self.tuning / "selection_summary.json")
        self.ds = int(self.sel["D_star"])
        self.d10 = int(self.sel["D_flagship"])
        self.best = self.sel["best_baseline"]
        shown = sorted({256, 1000, self.ds, self.d10, 20000})
        if len(shown) > 5:
            shown.remove(1000)
        self.shown_D = shown
        self.dcolor = dict(zip(shown, BLUE_RAMPS[len(shown)]))

    def hdc_color(self, D: int) -> str:
        """Color of binary HDC at dimension D (fixed across figures)."""
        return self.dcolor.get(D, MODEL_COLORS["hdc_bin"])


def pct(a) -> np.ndarray:
    return 100.0 * np.asarray(a, dtype=float)


def curve(df: pd.DataFrame, model: str, xcol: str = "value") -> tuple[np.ndarray, ...]:
    g = df[df["model"] == model].sort_values(xcol)
    return g[xcol].to_numpy(), pct(g["mean"]), pct(g["ci_lo"]), pct(g["ci_hi"])


def legend_below(fig: plt.Figure, handles, labels, ncol: int, y: float = -0.02) -> None:
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               handlelength=2.6, columnspacing=1.4)


# ----------------------------------------------------------------------------------------------------------------------
def f1_pipeline(c: Ctx) -> None:
    """Pipeline diagram: where the faults go."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, text, faulty=False, protected=False, fs=6.5):
        fc = "#fdecec" if faulty else ("#f3f3f3" if protected else "white")
        ec = FAULT_RED if faulty else AXIS
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec,
                                    lw=1.0 if faulty else 0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3)

    def arrow(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0 + 0.4, y), (x1 - 0.4, y), arrowstyle="-|>", mutation_scale=7, color=INK_2,
                                     lw=0.8))

    h = 12
    # HDC row: boxes (x, width)
    y1 = 24.5
    ax.text(0, 40.5, "HDC (1-bit prototypes)", fontsize=7.8, fontweight="bold", color=INK)
    xs = [(0.3, 12.7), (16.2, 11.6), (31.0, 20.0), (54.2, 11.6), (69.0, 15.6), (87.8, 12.0)]
    texts = ["window $x$\n561 features", "center\n$x-\\mu$\n(protected)",
             "project: $P(x-\\mu)$\n$P\\in\\{\\pm1\\}^{D\\times 561}$\nS1 rebuilt, S2 stored",
             "sign\n$h\\in\\{\\pm1\\}^{D}$", "6 prototypes\n$c_k\\in\\{\\pm1\\}^{D}$\n$6D$ stored bits",
             "nearest\n(Hamming)\n$\\hat y$"]
    for (x, w), t in zip(xs, texts):
        box(x, y1, w, h, t, faulty=t.startswith("6 prototypes"), protected=t.startswith("center"))
    for (xa, wa), (xb, _) in zip(xs[:-1], xs[1:]):
        arrow(xa + wa, xb, y1 + h / 2)
    ax.text(69.0 + 7.8, y1 + h + 1.3, "bit flips (S1 and S2)", ha="center", fontsize=6.6, color=FAULT_RED)
    ax.text(31.0 + 10.0, y1 + h + 1.3, "bit flips (S2 only)", ha="center", fontsize=6.6, color=FAULT_RED)
    # Baseline row
    y2 = 3.5
    ax.text(0, 19.5, "Baselines (NC, LDA, LR, linear SVM, MLP)", fontsize=7.8, fontweight="bold", color=INK)
    xs2 = [(0.3, 12.7), (18.5, 41.5), (64.5, 19.8), (87.8, 12.0)]
    texts2 = ["window $x$\n561 features",
              "stored parameters: $W, b$ (linear, MLP)\nor class means $\\mu_k$ (NC)\nfloat32 or int8 (scales protected)",
              "6 class scores\n(float64 arithmetic)", "arg max\n$\\hat y$"]
    for (x, w), t in zip(xs2, texts2):
        box(x, y2, w, h, t, faulty=t.startswith("stored"))
    for (xa, wa), (xb, _) in zip(xs2[:-1], xs2[1:]):
        arrow(xa + wa, xb, y2 + h / 2)
    ax.text(18.5 + 20.75, y2 + h + 1.3, "bit flips (S1)", ha="center", fontsize=6.6, color=FAULT_RED)
    save_fig(fig, "F1_pipeline", c.out)


def f2_validation_vs_D(c: Ctx) -> None:
    """Mean validation accuracy (+- std over 7 volunteer folds) vs D, with and without retraining."""
    sweep = pd.read_csv(c.tuning / "hdc_sweep.csv")
    sel = pd.read_csv(c.tuning / "hdc_selection.csv")
    bsel = pd.read_csv(c.tuning / "baseline_selection.csv").set_index("model")
    Ds = sel["D"].astype(int).to_numpy()
    best_e = dict(zip(sel["D"].astype(int), sel["best_epochs"].astype(int)))
    def stat(col, epochs_of):
        rows = [sweep[(sweep["D"] == D) & (sweep["epochs"] == epochs_of(D))][col] for D in Ds]
        return pct([r.mean() for r in rows]), pct([r.std(ddof=1) for r in rows])
    m_rt, s_rt = stat("val_acc", lambda D: best_e[D])
    m_e0, s_e0 = stat("val_acc", lambda D: 0)
    m_8, s_8 = stat("val_acc_int8", lambda D: best_e[D])
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.62, 2.6))
    best = m_rt.max()
    ax.axhspan(best - 0.5, best, color=MODEL_COLORS["hdc_bin"], alpha=0.08, lw=0)
    for m, s, col, ls, lw, lab, mk in [
            (m_rt, s_rt, MODEL_COLORS["hdc_bin"], "-", LW_HDC, "HDC 1-bit, retrained ($E^\\star(D)$)", "o"),
            (m_e0, s_e0, "#84b9f3", DOTTED, LW_HDC, "HDC 1-bit, single pass ($E=0$)", "o"),
            (m_8, s_8, MODEL_COLORS["hdc_int8"], "-", LW_NORMAL, "HDC 8-bit (same sums)", "s")]:
        ax.fill_between(Ds, m - s, m + s, color=col, alpha=0.10, lw=0)
        ax.plot(Ds, m, color=col, ls=ls, lw=lw, marker=mk, ms=3.5, mec="white", mew=0.6, label=lab)
    for fam, ls in [("nc", "-"), (c.best, "-")]:
        v = 100 * bsel.loc[fam, "mean_acc"]
        ax.axhline(v, color=MODEL_COLORS[fam], lw=1.0, ls=ls)
        ax.text(Ds[0], v + 0.4, f"{MODEL_LABELS[fam]} ({v:.1f}%)", fontsize=6.8, color=INK_2, va="bottom")
    ax.axvline(c.ds, color=INK_2, lw=0.8, ls=DOTTED)
    ax.text(c.ds * 1.07, 95.6, f"$D^\\star$ = {c.ds:,}", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(Ds)
    ax.set_xticklabels([f"{d:,}" if d < 1000 else f"{d // 1000}k" for d in Ds])
    ax.minorticks_off()
    ax.set_xlabel("Hypervector dimension $D$ (log scale)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(75, 97)
    ax.legend(loc="lower right", fontsize=6.6)
    save_fig(fig, "F2_validation_vs_D", c.out)


def f3_main(c: Ctx) -> None:
    """Main result: test accuracy vs p, float32 panel and int8 panel, with binary HDC in both."""
    s1 = pd.read_csv(c.faults / "s1_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.75), sharey=True)
    handles = {}
    for ax, fmt, title in [(axes[0], "float32", "(a) Baselines stored as float32"),
                           (axes[1], "int8", "(b) Baselines stored as int8")]:
        for fam in BASE:
            x, m, lo, hi = curve(s1, f"{fam}_{fmt}")
            st = line_style(fam, fmt)
            plot_band(ax, p_to_x(x), m, lo, hi, None, st)
            handles[f"{fam}_{fmt}"] = Line2D([], [], **st)
        for D in (c.ds, c.d10):
            x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
            st = {"color": c.hdc_color(D), "linestyle": "-", "linewidth": LW_HDC}
            plot_band(ax, p_to_x(x), m, lo, hi, None, st, zorder=4)
            handles[f"hdc{D}"] = Line2D([], [], **st)
        ax.axhline(100 / 6, color=INK_2, lw=0.7, ls=DOTTED)
        setup_p_axis(ax, "Bit-flip probability $p$")
        ax.set_title(title, loc="left")
        ax.set_ylim(-2, 100)
    axes[1].text(0.012, 100 / 6 - 6.5, "chance (1/6)", fontsize=6.5, color=INK_2, ha="right")
    axes[0].set_ylabel("Test accuracy (%)")
    order = [f"hdc{c.ds}", f"hdc{c.d10}"] + [f"{f}_float32" for f in BASE] + [f"{f}_int8" for f in BASE]
    labels = {f"hdc{c.ds}": f"HDC 1-bit, $D$ = {c.ds:,} ($D^\\star$)", f"hdc{c.d10}": f"HDC 1-bit, $D$ = {c.d10:,}"}
    labels.update({f"{f}_{fmt}": f"{MODEL_LABELS[f]} ({fmt})" for f in BASE for fmt in ("float32", "int8")})
    legend_below(fig, [handles[k] for k in order], [labels[k] for k in order], ncol=3, y=0.0)
    fig.subplots_adjust(wspace=0.08)
    save_fig(fig, "F3_main_result", c.out)


def f4_hdc_D(c: Ctx) -> None:
    """Binary HDC under S1 for several D, and the summary metrics for every D."""
    s1 = pd.read_csv(c.faults / "s1_curves.csv")
    summ = pd.read_csv(c.faults / "s1_summary.csv")
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    for D in c.shown_D:
        x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
        plot_band(ax, p_to_x(x), m, lo, hi, f"$D$ = {D:,}", {"color": c.hdc_color(D), "linestyle": "-",
                                                              "linewidth": LW_NORMAL + 0.6})
    setup_p_axis(ax, "Bit-flip probability $p$", compact=True)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(a) HDC 1-bit, scenario S1", loc="left")
    ax.legend(loc="lower left", fontsize=6.5)
    ax.set_ylim(30, 100)
    h = summ[summ["model"].str.match(r"^hdc_bin_D\d+$")].copy()
    h["D"] = h["model"].str.extract(r"D(\d+)$")[0].astype(int)
    h = h.sort_values("D")
    ax2 = fig.add_subplot(gs[1])
    yerr = np.vstack([h["auc"] - h["auc_lo"], h["auc_hi"] - h["auc"]])
    ax2.errorbar(h["D"], h["auc"], yerr=yerr, color=MODEL_COLORS["hdc_bin"], lw=LW_NORMAL, marker="o", ms=3.5,
                 mec="white", mew=0.6, capsize=2)
    ax2.set_title("(b) Robustness AUC", loc="left")
    ax2.set_ylabel("Robustness AUC")
    ax3 = fig.add_subplot(gs[2])
    p5 = h["p5_interp"].to_numpy()
    yerr = np.vstack([p5 - h["p5_lo"].to_numpy(), h["p5_hi"].to_numpy() - p5])
    ax3.errorbar(h["D"], p5, yerr=np.clip(yerr, 0, None), color=MODEL_COLORS["hdc_bin"], lw=LW_NORMAL, marker="o",
                 ms=3.5, mec="white", mew=0.6, capsize=2)
    ax3.set_ylim(0, None)
    ax3.set_title("(c) p@5 (interpolated)", loc="left")
    ax3.set_ylabel("$p$ at a 5-pp drop")
    for a in (ax2, ax3):
        a.set_xscale("log")
        a.set_xticks([256, 1000, 5000, 20000])
        a.set_xticklabels(["256", "1k", "5k", "20k"])
        a.minorticks_off()
        a.set_xlabel("$D$ (log scale)")
    save_fig(fig, "F4_hdc_dimension", c.out)


def f5_controls(c: Ctx) -> None:
    """Controls: 1-bit vs 8-bit HDC; int8 NC vs int8 linear models; S1 vs S2; retraining vs single pass."""
    s1 = pd.read_csv(c.faults / "s1_curves.csv")
    s2 = pd.read_csv(c.faults / "s2_curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.1), sharey=True)
    (a, b), (cc, d) = axes
    for D, mk in ((c.ds, "o"), (c.d10, "s")):
        x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
        plot_band(a, p_to_x(x), m, lo, hi, f"1-bit, $D$ = {D:,}", {"color": c.hdc_color(D), "linestyle": "-",
                                                                    "linewidth": LW_HDC})
        x, m, lo, hi = curve(s1, f"hdc_int8_D{D}")
        plot_band(a, p_to_x(x), m, lo, hi, f"8-bit, $D$ = {D:,}", {"color": MODEL_COLORS["hdc_int8"],
                                                                    "linestyle": "-", "linewidth": LW_NORMAL},
                  marker=mk)
    a.set_title("(a) Storage: HDC 1-bit vs 8-bit", loc="left")
    a.legend(loc="lower left", fontsize=6.3)
    for fam in ("nc", "lr", "svm", "lda"):
        x, m, lo, hi = curve(s1, f"{fam}_int8")
        plot_band(b, p_to_x(x), m, lo, hi, f"{MODEL_LABELS[fam]} (int8)", line_style(fam, "int8"))
    b.set_title("(b) Prototype: int8 NC vs int8 linear", loc="left")
    b.legend(loc="upper right", fontsize=6.3)
    for D in (c.ds, c.d10):
        x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
        plot_band(cc, p_to_x(x), m, lo, hi, f"S1, $D$ = {D:,}", {"color": c.hdc_color(D), "linestyle": "-",
                                                                  "linewidth": LW_HDC})
        x, m, lo, hi = curve(s2, f"hdc_bin_D{D}")
        plot_band(cc, p_to_x(x), m, lo, hi, f"S2, $D$ = {D:,}", {"color": c.hdc_color(D), "linestyle": DOTTED,
                                                                  "linewidth": LW_HDC})
    cc.set_title("(c) Scenario: S1 vs S2 (HDC)", loc="left")
    cc.legend(loc="lower left", fontsize=6.3)
    for D in (c.ds, c.d10):
        x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
        plot_band(d, p_to_x(x), m, lo, hi, f"retrained, $D$ = {D:,}", {"color": c.hdc_color(D), "linestyle": "-",
                                                                        "linewidth": LW_HDC})
        x, m, lo, hi = curve(s1, f"hdc_bin_e0_D{D}")
        plot_band(d, p_to_x(x), m, lo, hi, f"single pass, $D$ = {D:,}", {"color": c.hdc_color(D),
                                                                          "linestyle": DOTTED, "linewidth": LW_HDC})
    x, m, lo, hi = curve(s1, "nc_int8")
    plot_band(d, p_to_x(x), m, lo, hi, "Nearest centroid (int8)", line_style("nc", "int8"))
    d.set_title("(d) Lifting: single-pass HDC vs NC", loc="left")
    d.legend(loc="lower left", fontsize=6.3)
    for ax in axes.ravel():
        setup_p_axis(ax, "Bit-flip probability $p$")
        ax.set_ylim(0, 100)
    for ax in (a, cc):
        ax.set_ylabel("Test accuracy (%)")
    fig.subplots_adjust(hspace=0.55, wspace=0.08)
    save_fig(fig, "F5_controls", c.out)


def f6_bit_position(c: Ctx) -> None:
    """E1: accuracy when one bit position is flipped in a random 1% of stored values."""
    e1 = pd.read_csv(c.extras / "e1_bit_position.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.3), sharey=True,
                             gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.06})
    for ax, fmt, nb in ((axes[0], "float32", 32), (axes[1], "int8", 8)):
        for fam in BASE:
            g = e1[e1["model"] == f"{fam}_{fmt}"].sort_values("bit")
            st = line_style(fam, fmt)
            ax.fill_between(g["bit"], pct(g["ci_lo"]), pct(g["ci_hi"]), color=st["color"], alpha=0.12, lw=0)
            ax.plot(g["bit"], pct(g["mean"]), marker="o", ms=2.6, mec="white", mew=0.4,
                    label=f"{MODEL_LABELS[fam]}", **st)
        for D in (c.ds,):
            g = e1[e1["model"] == f"hdc_bin_D{D}"]
            if len(g):
                ax.axhline(100 * g["mean"].iloc[0], color=c.hdc_color(D), lw=LW_HDC)
        ax.set_xlim(-0.6, nb - 0.4)
        ax.set_ylim(0, 100)
    ax0 = axes[0]
    for lo_, hi_, lab in ((0, 22, "mantissa"), (23, 30, "exponent"), (31, 31, "sign")):
        ax0.axvspan(lo_ - 0.5, hi_ + 0.5, color=GRID if lab != "exponent" else "#f6dede", alpha=0.45, lw=0, zorder=0)
        ax0.text((lo_ + hi_) / 2, 2, lab, ha="center", fontsize=6.6, color=INK_2)
    axes[1].axvspan(6.5, 7.5, color="#f6dede", alpha=0.45, lw=0, zorder=0)
    axes[1].text(7, 2, "sign", ha="center", fontsize=6.6, color=INK_2)
    ax0.set_xticks([0, 8, 16, 23, 30])
    ax0.set_xlabel("Flipped bit position $b$ (0 = least significant)")
    axes[1].set_xlabel("Flipped bit $b$")
    axes[1].set_xticks(range(8))
    ax0.set_title("(a) float32 (dashed)", loc="left")
    axes[1].set_title("(b) int8 (solid)", loc="left")
    ax0.set_ylabel("Test accuracy (%)")
    hs = [Line2D([], [], color=MODEL_COLORS[f], lw=LW_NORMAL) for f in BASE]
    hs.append(Line2D([], [], color=c.hdc_color(c.ds), lw=LW_HDC))
    legend_below(fig, hs, [MODEL_LABELS[f] for f in BASE] + [f"HDC 1-bit ($D$ = {c.ds:,}), any 1% of bits"],
                 ncol=3, y=-0.02)
    save_fig(fig, "F6_bit_position", c.out)


def f7_msb(c: Ctx) -> None:
    """E2: flipping the most significant bit of k random stored values."""
    e2 = pd.read_csv(c.extras / "e2_msb.csv")
    panels = [("float32 exponent MSB (bit 30)", "(a) float32, bit 30", "float32"),
              ("float32 sign (bit 31)", "(b) float32, bit 31 (sign)", "float32"),
              ("int8 MSB (bit 7)", "(c) int8, bit 7 (sign)", "int8")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.25), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (variant, title, fmt) in zip(axes, panels):
        for fam in BASE:
            g = e2[(e2["model"] == f"{fam}_{fmt}") & (e2["variant"] == variant)].sort_values("k")
            st = line_style(fam, fmt)
            plot_band(ax, g["k"].to_numpy(), pct(g["mean"]), pct(g["ci_lo"]), pct(g["ci_hi"]), MODEL_LABELS[fam], st)
        for D in (c.ds, c.d10):
            g = e2[(e2["model"] == f"hdc_bin_D{D}")].sort_values("k")
            plot_band(ax, g["k"].to_numpy(), pct(g["mean"]), pct(g["ci_lo"]), pct(g["ci_hi"]), None,
                      {"color": c.hdc_color(D), "linestyle": "-", "linewidth": LW_HDC}, zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel("Values flipped, $k$")
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_ylim(-2, 100)
    axes[0].set_ylabel("Test accuracy (%)")
    hs = [Line2D([], [], color=MODEL_COLORS[f], lw=LW_NORMAL) for f in BASE]
    hs += [Line2D([], [], color=c.hdc_color(D), lw=LW_HDC) for D in (c.ds, c.d10)]
    legend_below(fig, hs, [MODEL_LABELS[f] for f in BASE] + [f"HDC 1-bit, $k$ random bits ($D$ = {D:,})"
                                                              for D in (c.ds, c.d10)], ncol=3, y=-0.07)
    save_fig(fig, "F7_msb_flips", c.out)


def f8_theory(c: Ctx) -> None:
    """E3: predicted vs measured S1 accuracy of binary HDC; distribution of normalized margins."""
    th = pd.read_csv(c.extras / "e3_theory.csv")
    wm = pd.read_csv(c.extras / "e3_window_margins.csv")
    Ds = sorted(th["D"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.6), gridspec_kw={"width_ratios": [1.5, 1],
                                                                                "wspace": 0.3})
    ax = axes[0]
    for D in Ds:
        g = th[th["D"] == D].sort_values("p")
        col = c.hdc_color(int(D))
        x = p_to_x(g["p"])
        ax.plot(x, pct(g["pred_gauss"]), color=col, lw=LW_NORMAL)
        ax.errorbar(x, pct(g["measured"]), yerr=[pct(g["measured"] - g["measured_lo"]),
                                                 pct(g["measured_hi"] - g["measured"])],
                    fmt="o", color=col, ms=3.2, mec="white", mew=0.5, elinewidth=0.8, capsize=0, label=f"{D:,}")
    setup_p_axis(ax, "Bit-flip probability $p$")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(a) Measured (dots, 95% CI) vs predicted (lines)", loc="left")
    ax.legend(title="$D$", loc="lower left", fontsize=6.5, title_fontsize=6.8)
    ax.set_ylim(30, 100)
    ax2 = axes[1]
    for D in Ds:
        v = np.sort(wm[wm["D"] == D]["norm_margin"].to_numpy())
        ax2.plot(v, np.arange(1, v.size + 1) / v.size, color=c.hdc_color(int(D)), lw=LW_NORMAL, label=f"{D:,}")
    ax2.axvline(0, color=INK_2, lw=0.7)
    ax2.set_xlim(-0.06, 0.12)
    ax2.set_xlabel("Normalized clean margin $m/D$")
    ax2.set_ylabel("Fraction of test windows")
    ax2.set_title("(b) Margin distribution (ECDF)", loc="left")
    ax2.legend(title="$D$", loc="lower right", fontsize=6.5, title_fontsize=6.8)
    save_fig(fig, "F8_theory_vs_experiment", c.out)


def f9_angles(c: Ctx) -> None:
    """E4: normalized Hamming distance vs theta/pi for random training pairs."""
    df = pd.read_csv(c.extras / "e4_angles.csv")
    summ = pd.read_csv(c.extras / "e4_summary.csv").set_index("D")
    Ds = [int(col.split("D")[1]) for col in df.columns if col.startswith("ham_D")]
    fig, axes = plt.subplots(1, len(Ds), figsize=(TEXT_WIDTH_IN * 0.8, 2.45), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.16})
    lim = (0, max(0.75, float(df["theta_over_pi"].max()) + 0.02))
    for ax, D in zip(np.atleast_1d(axes), Ds):
        ax.plot(lim, lim, color=INK_2, lw=0.8)
        ax.scatter(df["theta_over_pi"], df[f"ham_D{D}"], s=3, color=c.hdc_color(D), alpha=0.45, lw=0)
        r = summ.loc[D]
        ax.set_title(f"$D$ = {D:,}   RMSE = {r['rmse']:.4f}", loc="left")
        ax.text(0.03, lim[1] - 0.06, f"expected SD $\\approx$ {r['expected_sd_mean']:.4f}", fontsize=6.6, color=INK_2)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Angle $\\theta/\\pi$ of centered features")
    np.atleast_1d(axes)[0].set_ylabel("Normalized Hamming distance")
    save_fig(fig, "F9_angle_preservation", c.out)


def f10_confusion(c: Ctx) -> None:
    """E8: row-normalized confusion matrices (recall per true class)."""
    cm = load_json(c.extras / "e8_confusion.json")
    keys = [k for k in cm if k != "labels"]
    clean_hdc = [k for k in keys if k.startswith("hdc") and k.endswith("_clean")][0]
    clean_best = [k for k in keys if not k.startswith("hdc") and k.endswith("_clean")][0]
    faulty = [k for k in keys if "p0.1" in k][0]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be",
                                                      "#0e3d7e"])
    titles = [f"(a) HDC 1-bit, $D$ = {c.ds:,}, clean", f"(b) {MODEL_LABELS[c.best]} (float32), clean",
              f"(c) HDC 1-bit, $D$ = {c.ds:,}, $p$ = 0.1"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.35), gridspec_kw={"wspace": 0.12})
    for ax, key, title in zip(axes, [clean_hdc, clean_best, faulty], titles):
        M = np.array(cm[key], dtype=float)
        R = 100 * M / M.sum(axis=1, keepdims=True)
        ax.imshow(R, cmap=cmap, vmin=0, vmax=100)
        for i in range(6):
            for j in range(6):
                if R[i, j] >= 0.5:
                    ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=6.2,
                            color="white" if R[i, j] > 55 else INK)
        ax.set_xticks(range(6))
        ax.set_xticklabels(SHORT_NAMES, rotation=45, fontsize=6.3)
        ax.set_yticks(range(6))
        ax.set_yticklabels(SHORT_NAMES if ax is axes[0] else [], fontsize=6.3)
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=7.2)
        ax.set_xlabel("Predicted", fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("True", fontsize=7)
    save_fig(fig, "F10_confusion", c.out)


def f11_memory(c: Ctx) -> None:
    """E6: clean accuracy vs stored bits; marker area grows with p@5."""
    eff = pd.read_csv(c.extras / "e6_efficiency.csv")
    eff = eff[eff["model"] != "rbf_svm"]

    def size(row) -> float:
        if row["p5_status"] == "below_grid":
            return 10.0
        p5 = row["p5_interp"] if row["p5_status"] == "ok" else row["p5_discrete"]
        return 12.0 + 28.0 * (np.log10(max(p5, 1e-5)) + 5.0)

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.9))
    fig.subplots_adjust(right=0.66)
    h = eff[eff["model"].str.match(r"^hdc_bin_D\d+$")].copy()
    h["D"] = h["model"].str.extract(r"D(\d+)$")[0].astype(int)
    h = h.sort_values("D")
    ax.plot(h["n_bits"], pct(h["acc"]), color=MODEL_COLORS["hdc_bin"], lw=1.0, zorder=2)
    ax.scatter(h["n_bits"], pct(h["acc"]), s=[size(r) for _, r in h.iterrows()], color=MODEL_COLORS["hdc_bin"],
               edgecolors="white", linewidths=0.8, zorder=3, label="HDC 1-bit (prototypes)")
    ax.plot(h["n_bits_with_projection"], pct(h["acc"]), color="#84b9f3", lw=0.8, ls=DOTTED, zorder=1)
    ax.scatter(h["n_bits_with_projection"], pct(h["acc"]), s=14, facecolors="white", edgecolors="#84b9f3",
               linewidths=0.9, zorder=2, label="HDC 1-bit + stored projection")
    offsets = {256: (5, -10), c.ds: (-6, -13), 20000: (-6, -14)}
    for _, r in h.iterrows():
        if r["D"] in offsets:
            ax.annotate(f"$D$={r['D']:,}", (r["n_bits"], 100 * r["acc"]), xytext=offsets[r["D"]],
                        textcoords="offset points", fontsize=6.3, color=INK_2)
    for key in [f"hdc_int8_D{c.ds}"]:
        r = eff[eff["model"] == key].iloc[0]
        ax.scatter(r["n_bits"], 100 * r["acc"], s=size(r), color=MODEL_COLORS["hdc_int8"], edgecolors="white",
                   linewidths=0.8, zorder=3, label=f"HDC 8-bit ($D$ = {c.ds:,})")
    dodge = {"lda": 0.86, "lr": 1.0, "svm": 1.16, "nc": 1.0, "mlp": 1.0}   # x-offsets so equal-size markers stay visible
    for fam in BASE:
        for fmt, mk in (("float32", "D"), ("int8", "o")):
            r = eff[eff["model"] == f"{fam}_{fmt}"].iloc[0]
            ax.scatter(r["n_bits"] * dodge[fam], 100 * r["acc"], s=size(r), marker=mk, color=MODEL_COLORS[fam],
                       edgecolors="white", linewidths=0.8, zorder=3,
                       label=f"{MODEL_LABELS[fam]}" if fmt == "int8" else None)
    ax.set_xscale("log")
    ax.set_xlabel("Stored bits (log scale)")
    ax.set_ylabel("Clean test accuracy (%)")
    leg1 = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.2, markerscale=0.7)
    ax.add_artist(leg1)
    key_h = [Line2D([], [], marker="D", color="#9c9c9c", ls="", ms=4),
             Line2D([], [], marker="o", color="#9c9c9c", ls="", ms=4)]
    key_h += [plt.scatter([], [], s=12.0 + 28.0 * (np.log10(v) + 5.0), color="#c8c8c8", edgecolors="white")
              for v in (1e-4, 1e-2, 0.4)]
    ax.legend(key_h, ["float32", "int8", "p@5 = $10^{-4}$", "p@5 = $10^{-2}$", "p@5 = 0.4"], loc="lower left",
              bbox_to_anchor=(1.02, 0.0), fontsize=6.2, frameon=False, title="shape = format, area = p@5",
              title_fontsize=6.3, labelspacing=0.9)
    save_fig(fig, "F11_accuracy_vs_memory", c.out)


def f12_input(c: Ctx) -> None:
    """E5: clean models on corrupted test inputs."""
    e5 = pd.read_csv(c.extras / "e5_input.csv")
    panels = [("gaussian", "(a) Gaussian noise $\\sigma$", lambda v: f"{v:g}"),
              ("dropout", "(b) Features zeroed", lambda v: f"{v:g}"),
              ("input_msb", "(c) int8 input MSB flips $k$", lambda v: f"{int(v)}"),
              ("input_float_msb", "(d) float32 input bit 30, $k$", lambda v: f"{int(v)}")]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (kind, title, fmt) in zip(axes, panels):
        g0 = e5[e5["corruption"] == kind]
        levels = sorted(g0["level"].unique())
        xs = np.arange(len(levels))
        for key in BASE + [f"hdc_bin_D{c.ds}", f"hdc_bin_D{c.d10}"]:
            g = g0[g0["model"] == key].set_index("level").reindex(levels)
            if key.startswith("hdc"):
                D = int(key.split("D")[1])
                st = {"color": c.hdc_color(D), "linestyle": "-", "linewidth": LW_HDC}
            else:
                st = line_style(key, "float32")
            plot_band(ax, xs, pct(g["mean"]), pct(g["ci_lo"]), pct(g["ci_hi"]), None, st, marker="o")
        ax.set_xticks(xs)
        ax.set_xticklabels([fmt(v) for v in levels], fontsize=6.6, rotation=45 if len(levels) > 6 else 0)
        ax.set_title(title, loc="left", fontsize=6.8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Test accuracy (%)")
    hs = [Line2D([], [], **line_style(f, "float32")) for f in BASE]
    hs += [Line2D([], [], color=c.hdc_color(D), lw=LW_HDC) for D in (c.ds, c.d10)]
    legend_below(fig, hs, [f"{MODEL_LABELS[f]} (float32)" for f in BASE] +
                 [f"HDC 1-bit ($D$ = {D:,})" for D in (c.ds, c.d10)], ncol=3, y=-0.03)
    save_fig(fig, "F12_input_corruption", c.out)


def f13_nearest_mean(c: Ctx) -> None:
    """E11: the nearest-class-mean rule raw, lifted with real or binarized means, and at D -> infinity (test set)."""
    e = pd.read_csv(c.extras / "e11_nearest_mean.csv")
    clean = pd.read_csv(c.final / "clean_test.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.9))
    for variant, lab, st in [
            ("lifted_real", "nearest mean, lifted, real-valued means",
             {"color": MODEL_COLORS["other"], "linestyle": "-", "linewidth": LW_NORMAL, "marker": "o"}),
            ("lifted_sign", "nearest mean, lifted, binarized means (= single-pass HDC)",
             {"color": "#84b9f3", "linestyle": DOTTED, "linewidth": LW_HDC, "marker": "o"})]:
        g = e[e["variant"] == variant].sort_values("D")
        ax.fill_between(g["D"], pct(g["acc_ci_lo"]), pct(g["acc_ci_hi"]), color=st["color"], alpha=0.12, lw=0)
        ax.plot(g["D"], pct(g["acc"]), ms=3.5, mec="white", mew=0.6, label=lab, **st)
    h = clean[clean.index.str.match(r"^hdc_bin_D\d+$")].copy()
    h["D"] = h.index.str.extract(r"D(\d+)$")[0].astype(int).to_numpy()
    h = h.sort_values("D")
    ax.plot(h["D"], pct(h["acc"]), color=MODEL_COLORS["hdc_bin"], lw=LW_HDC, marker="o", ms=3.5, mec="white",
            mew=0.6, label="HDC after retraining")
    refs = [(100 * e[e["variant"] == "kernel_limit"]["acc"].iloc[0], MODEL_COLORS["other"], DOTTED,
             "nearest mean, lifted, $D\\to\\infty$ (arc-cosine kernel)"),
            (100 * e[e["variant"] == "raw"]["acc"].iloc[0], MODEL_COLORS["nc"], (0, (4, 2)),
             "nearest mean, raw features (nearest centroid, no lifting)"),
            (100 * clean.loc[f"{c.best}_float32", "acc"], MODEL_COLORS[c.best], "-", f"{MODEL_LABELS[c.best]} (best baseline)")]
    for v, col, ls, lab in refs:
        ax.axhline(v, color=col, lw=1.1, ls=ls, label=lab)
    ax.set_xscale("log")
    ds_grid = sorted(int(d) for d in h["D"])
    ax.set_xticks(ds_grid)
    ax.set_xticklabels([f"{d // 1000}k" if d >= 1000 else str(d) for d in ds_grid])
    ax.minorticks_off()
    ax.set_xlabel("Hypervector dimension $D$ (log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(78, 98)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    save_fig(fig, "F13_nearest_mean", c.out)


# ---------------------------------------------------------------- appendix figures
def fa_lenient(c: Ctx) -> None:
    """Strict vs lenient non-finite rule for the float32 baselines, and the non-finite rate."""
    strict = pd.read_csv(c.faults / "s1_curves.csv")
    len_ = pd.read_csv(c.faults / "s1_curves_lenient.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.4), gridspec_kw={"wspace": 0.3})
    for fam in BASE:
        for df, ls in ((strict, line_style(fam, "float32")["linestyle"]), (len_, DOTTED)):
            x, m, lo, hi = curve(df, f"{fam}_float32")
            axes[0].plot(p_to_x(x), m, color=MODEL_COLORS[fam], ls=ls, lw=LW_NORMAL)
        g = strict[strict["model"] == f"{fam}_float32"].sort_values("value")
        axes[1].plot(p_to_x(g["value"]), pct(g["mean_frac_nonfinite"]), color=MODEL_COLORS[fam],
                     ls=line_style(fam, "float32")["linestyle"], lw=LW_NORMAL, label=MODEL_LABELS[fam])
    for ax in axes:
        setup_p_axis(ax, "Bit-flip probability $p$")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("(a) float32: strict (dashed) vs lenient (dotted)", loc="left", fontsize=7.6)
    axes[1].set_ylabel("Windows with a NaN/Inf score (%)")
    axes[1].set_title("(b) Non-finite scores", loc="left", fontsize=7.6)
    axes[1].legend(fontsize=6.3, loc="upper left")
    save_fig(fig, "FA1_nonfinite_rule", c.out)


def fa_class_recall(c: Ctx) -> None:
    """Per-class recall vs p for HDC(D*) and the best baseline (float32, int8)."""
    r = pd.read_csv(c.extras / "e8_class_recall.csv")
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.6), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.35})
    for k, ax in enumerate(axes.ravel()):
        for key in sorted(r["model"].unique()):
            g = r[(r["model"] == key) & (r["class"] == k)].sort_values("p")
            if key.startswith("hdc"):
                st = {"color": c.hdc_color(c.ds), "linestyle": "-", "linewidth": LW_HDC}
            else:
                fam, fmt = key.rsplit("_", 1)
                st = line_style(fam, fmt)
            ax.plot(p_to_x(g["p"]), pct(g["recall"]), **st)
        setup_p_axis(ax, "")
        ax.set_title(SHORT_NAMES[k], loc="left", fontsize=7.6)
        ax.set_ylim(0, 102)
        ax.tick_params(axis="x", labelsize=5.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Recall (%)")
    for ax in axes[1, :]:
        ax.set_xlabel("$p$", fontsize=7)
    hs = [Line2D([], [], color=c.hdc_color(c.ds), lw=LW_HDC), Line2D([], [], **line_style(c.best, "float32")),
          Line2D([], [], **line_style(c.best, "int8"))]
    legend_below(fig, hs, [f"HDC 1-bit ($D$ = {c.ds:,})", f"{MODEL_LABELS[c.best]} (float32)",
                           f"{MODEL_LABELS[c.best]} (int8)"], ncol=3, y=0.01)
    save_fig(fig, "FA2_class_recall", c.out)


def fa_seeds(c: Ctx) -> None:
    """E9: spread over 5 seeds of clean accuracy and AUC."""
    s = pd.read_csv(c.extras / "e9_seeds.csv")
    groups = [("hdc_bin", f"HDC 1-bit\n$D$ = {c.ds:,}", c.hdc_color(c.ds)),
              ("mlp_float32", "MLP\nfloat32", MODEL_COLORS["mlp"]), ("mlp_int8", "MLP\nint8", MODEL_COLORS["mlp"])]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN * 0.8, 2.2), gridspec_kw={"wspace": 0.4})
    for i, (fam, lab, col) in enumerate(groups):
        g = s[s["family"] == fam]
        jitter = np.linspace(-0.12, 0.12, len(g))
        axes[0].scatter(i + jitter, pct(g["clean_acc"]), s=16, color=col, edgecolors="white", linewidths=0.6)
        axes[1].scatter(i + jitter, g["auc"], s=16, color=col, edgecolors="white", linewidths=0.6)
    for ax, ylab in ((axes[0], "Clean test accuracy (%)"), (axes[1], "Robustness AUC")):
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[1] for g in groups], fontsize=6.6)
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.5, len(groups) - 0.5)
    axes[1].set_ylim(0, 1)
    save_fig(fig, "FA3_seed_variability", c.out)


# ---------------------------------------------------------------- slide versions (larger type, fewer series)
def _slide_style() -> None:
    apply_style()
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
                         "ytick.labelsize": 13, "legend.fontsize": 13})


def s_main(c: Ctx) -> None:
    """Slide: main result, float32 and int8 panels with HDC."""
    _slide_style()
    s1 = pd.read_csv(c.faults / "s1_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, fmt, title in [(axes[0], "float32", "Baselines stored as float32"),
                           (axes[1], "int8", "Baselines stored as int8")]:
        for fam in BASE:
            x, m, lo, hi = curve(s1, f"{fam}_{fmt}")
            st = dict(line_style(fam, fmt))
            st["linewidth"] = 2.4
            plot_band(ax, p_to_x(x), m, lo, hi, MODEL_LABELS[fam], st)
        for D in (c.ds, c.d10):
            x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
            plot_band(ax, p_to_x(x), m, lo, hi, f"HDC 1-bit, D = {D:,}", {"color": c.hdc_color(D), "linestyle": "-",
                                                                          "linewidth": 4.2}, zorder=4)
        setup_p_axis(ax, "Bit-flip probability p")
        ax.set_title(title, loc="left")
        ax.set_ylim(-2, 100)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    save_fig(fig, "S1_main_result", c.out)


def s_controls(c: Ctx) -> None:
    """Slide: 1-bit vs 8-bit HDC, and one exponent-MSB flip."""
    _slide_style()
    s1 = pd.read_csv(c.faults / "s1_curves.csv")
    e2 = pd.read_csv(c.extras / "e2_msb.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), gridspec_kw={"wspace": 0.28})
    a, b = axes
    for D in (c.ds, c.d10):
        x, m, lo, hi = curve(s1, f"hdc_bin_D{D}")
        plot_band(a, p_to_x(x), m, lo, hi, f"1-bit, D = {D:,}", {"color": c.hdc_color(D), "linestyle": "-",
                                                                  "linewidth": 4.2})
        x, m, lo, hi = curve(s1, f"hdc_int8_D{D}")
        plot_band(a, p_to_x(x), m, lo, hi, f"8-bit, D = {D:,}", {"color": MODEL_COLORS["hdc_int8"], "linestyle": "-",
                                                                  "linewidth": 2.4}, marker="o" if D == c.ds else "s")
    setup_p_axis(a, "Bit-flip probability p", compact=True)
    a.set_title("Same HDC model, 1-bit vs 8-bit storage", loc="left")
    a.set_ylabel("Test accuracy (%)")
    a.set_ylim(0, 100)
    a.legend(loc="lower left", frameon=False)
    for fam in BASE:
        g = e2[(e2["model"] == f"{fam}_float32") & (e2["variant"] == "float32 exponent MSB (bit 30)")].sort_values("k")
        st = dict(line_style(fam, "float32"))
        st["linewidth"] = 2.4
        plot_band(b, g["k"].to_numpy(), pct(g["mean"]), pct(g["ci_lo"]), pct(g["ci_hi"]), MODEL_LABELS[fam], st)
    g = e2[e2["model"] == f"hdc_bin_D{c.ds}"].sort_values("k")
    plot_band(b, g["k"].to_numpy(), pct(g["mean"]), pct(g["ci_lo"]), pct(g["ci_hi"]), f"HDC 1-bit (k random bits)",
              {"color": c.hdc_color(c.ds), "linestyle": "-", "linewidth": 4.2}, zorder=4)
    b.set_xscale("log")
    b.set_xlabel("Top exponent bits flipped, k")
    b.set_title("float32: flip bit 30 of k values", loc="left")
    b.set_ylim(0, 100)
    b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    save_fig(fig, "S2_controls_msb", c.out)


def s_theory(c: Ctx) -> None:
    """Slide: measured vs predicted HDC accuracy."""
    _slide_style()
    th = pd.read_csv(c.extras / "e3_theory.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for D in sorted(th["D"].unique()):
        g = th[th["D"] == D].sort_values("p")
        col = c.hdc_color(int(D))
        x = p_to_x(g["p"])
        ax.plot(x, pct(g["pred_gauss"]), color=col, lw=2.6)
        ax.plot(x, pct(g["measured"]), "o", color=col, ms=7, mec="white", mew=1.0, label=f"D = {int(D):,}")
    setup_p_axis(ax, "Bit-flip probability p")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(30, 100)
    ax.legend(loc="lower left", frameon=False, title="dots: measured, lines: predicted")
    save_fig(fig, "S3_theory", c.out)


def s_memory(c: Ctx) -> None:
    """Slide: clean accuracy vs stored bits (legend inside, large type)."""
    _slide_style()
    eff = pd.read_csv(c.extras / "e6_efficiency.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    h = eff[eff["model"].str.match(r"^hdc_bin_D\d+$")].copy()
    h["D"] = h["model"].str.extract(r"D(\d+)$")[0].astype(int)
    h = h.sort_values("D")
    ax.plot(h["n_bits"], pct(h["acc"]), "-o", color=MODEL_COLORS["hdc_bin"], lw=2.8, ms=10, mec="white",
            label="HDC 1-bit")
    ax.annotate("D = 256", (h["n_bits"].iloc[0], 100 * h["acc"].iloc[0]), xytext=(8, -18), textcoords="offset points",
                fontsize=13, color=INK_2)
    ax.annotate("D = 20,000", (h["n_bits"].iloc[-1], 100 * h["acc"].iloc[-1]), xytext=(-40, -24),
                textcoords="offset points", fontsize=13, color=INK_2)
    dodge = {"lda": 0.84, "lr": 1.0, "svm": 1.19, "nc": 1.0, "mlp": 1.0}
    for fam in BASE:
        for fmt, mk in (("float32", "D"), ("int8", "o")):
            r = eff[eff["model"] == f"{fam}_{fmt}"].iloc[0]
            ax.scatter(r["n_bits"] * dodge[fam], 100 * r["acc"], s=130, marker=mk, color=MODEL_COLORS[fam],
                       edgecolors="white", linewidths=1.0, zorder=3, label=MODEL_LABELS[fam] if fmt == "int8" else None)
    ax.set_xscale("log")
    ax.set_xlabel("Stored bits (log scale)")
    ax.set_ylabel("Clean test accuracy (%)")
    ax.set_ylim(82, 103.5)
    ax.set_yticks([84, 88, 92, 96])
    ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=12.5, markerscale=0.8, columnspacing=0.9,
              handletextpad=0.3, borderaxespad=0.2)
    save_fig(fig, "S4_memory", c.out)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    apply_style()
    np.random.seed(0)
    c = Ctx(args.debug)
    funcs = [f1_pipeline, f2_validation_vs_D, f3_main, f4_hdc_D, f5_controls, f6_bit_position, f7_msb, f8_theory,
             f13_nearest_mean,
             f9_angles, f10_confusion, f11_memory, f12_input, fa_lenient, fa_class_recall, fa_seeds,
             s_main, s_controls, s_theory, s_memory]
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    with timer() as t:
        for f in funcs:
            if only and not any(f.__name__.startswith(o) for o in only):
                continue
            f(c)
            print(f"  {f.__name__} done")
    if not args.debug and not only:
        record_runtime("05_figures", t["seconds"])
    print(f"Figures written to {c.out.relative_to(ROOT)} in {t['seconds']:.1f} s")


if __name__ == "__main__":
    main()
