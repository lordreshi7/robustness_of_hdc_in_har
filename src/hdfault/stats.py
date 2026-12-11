"""Statistics: confidence intervals, McNemar's test, and the robustness summary metrics.

p@5 (p_at_drop): the largest tested p such that the mean faulty accuracy is at least (clean accuracy - 5 pp) at that p
    and at every smaller tested p. We also report a log-linear interpolation between the last passing and the first
    failing p.
Robustness AUC: area under mean accuracy vs log10(p) over [1e-4, 0.4] (trapezoid rule) divided by the interval width,
    so that it lies in [0, 1].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as sps


def bootstrap_ci(correct: np.ndarray, n_boot: int, rng: np.random.Generator, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of a 0/1 vector (resampling windows)."""
    correct = np.asarray(correct, dtype=np.float64)
    n = correct.size
    idx = rng.integers(0, n, size=(n_boot, n))
    means = correct[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def cluster_bootstrap_ci(correct: np.ndarray, groups: np.ndarray, n_boot: int, rng: np.random.Generator,
                         level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of accuracy that resamples whole groups (volunteers) with replacement."""
    correct = np.asarray(correct, dtype=np.float64)
    ids = np.unique(groups)
    sums = np.array([correct[groups == g].sum() for g in ids])
    counts = np.array([(groups == g).sum() for g in ids])
    pick = rng.integers(0, ids.size, size=(n_boot, ids.size))
    accs = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(accs, a)), float(np.quantile(accs, 1 - a))


def t_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lower, upper) of a t-interval for the mean of i.i.d. trial values."""
    v = np.asarray(values, dtype=np.float64)
    m = float(v.mean())
    if v.size < 2 or np.all(v == v[0]):
        return m, m, m
    half = float(sps.t.ppf(0.5 + level / 2, df=v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return m, m - half, m + half


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """McNemar's test on paired predictions: exact two-sided binomial p-value and the chi-square (continuity) version.

    b = a right & b wrong, c = a wrong & b right.
    """
    a = np.asarray(correct_a, dtype=bool)
    b_ = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    n = b + c
    p_exact = float(sps.binomtest(b, n, 0.5).pvalue) if n > 0 else 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    p_chi2 = float(sps.chi2.sf(chi2, df=1)) if n > 0 else 1.0
    return {"b_a_right_b_wrong": b, "c_a_wrong_b_right": c, "n_discordant": n, "p_exact": p_exact,
            "chi2_cc": float(chi2), "p_chi2_cc": p_chi2}


def p_at_drop(p_grid: np.ndarray, mean_acc: np.ndarray, drop: float = 0.05) -> dict[str, Any]:
    """p@5 from a mean-accuracy curve. ``p_grid`` is ascending and starts with 0 (the clean model).

    Returns the discrete value, the log-linear interpolated value, and a status:
    'ok' (crossing inside the grid), 'below_grid' (fails at the smallest p > 0), 'above_grid' (never fails).
    """
    p = np.asarray(p_grid, dtype=np.float64)
    acc = np.asarray(mean_acc, dtype=np.float64)
    if p[0] != 0:
        raise ValueError("p_grid must start with 0 (clean accuracy)")
    thr = acc[0] - drop
    passes = acc[1:] >= thr - 1e-12
    if passes.all():
        return {"p_discrete": float(p[-1]), "p_interp": float(p[-1]), "status": "above_grid", "threshold": thr}
    first_fail = int(np.argmin(passes)) + 1          # index into p
    if first_fail == 1:
        return {"p_discrete": 0.0, "p_interp": float("nan"), "status": "below_grid", "threshold": thr}
    k = first_fail - 1                                  # last passing index
    x0, x1 = np.log10(p[k]), np.log10(p[first_fail])
    y0, y1 = acc[k], acc[first_fail]
    frac = (y0 - thr) / (y0 - y1) if y0 != y1 else 0.0
    return {"p_discrete": float(p[k]), "p_interp": float(10 ** (x0 + frac * (x1 - x0))), "status": "ok",
            "threshold": thr}


def robustness_auc(p_grid: np.ndarray, mean_acc: np.ndarray, p_lo: float = 1e-4, p_hi: float = 0.4) -> float:
    """Normalized area under mean accuracy vs log10 p over [p_lo, p_hi] (trapezoid rule); lies in [0, 1]."""
    p = np.asarray(p_grid, dtype=np.float64)
    acc = np.asarray(mean_acc, dtype=np.float64)
    sel = (p >= p_lo * (1 - 1e-9)) & (p <= p_hi * (1 + 1e-9))
    x = np.log10(p[sel])
    if x.size < 2 or not np.isclose(x[0], np.log10(p_lo)) or not np.isclose(x[-1], np.log10(p_hi)):
        raise ValueError("grid must contain both ends of the AUC interval")
    return float(np.trapezoid(acc[sel], x) / (x[-1] - x[0]))


def bootstrap_curve_metrics(acc_matrix: np.ndarray, p_grid: np.ndarray, n_boot: int, rng: np.random.Generator,
                            drop: float = 0.05, p_lo: float = 1e-4, p_hi: float = 0.4,
                            level: float = 0.95) -> dict[str, Any]:
    """Bootstrap over trials (independently at each p) for CIs of the AUC and the interpolated p@5.

    ``acc_matrix`` has shape (len(p_grid), n_trials).
    """
    n_p, n_t = acc_matrix.shape
    aucs, p5s = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n_t, size=(n_p, n_t))
        curve = np.take_along_axis(acc_matrix, idx, axis=1).mean(axis=1)
        aucs[i] = robustness_auc(p_grid, curve, p_lo, p_hi)
        r = p_at_drop(p_grid, curve, drop)
        # a resample that fails at the smallest tested p gets 0 ("below the grid"); it stays in the quantiles
        p5s[i] = r["p_interp"] if r["status"] == "ok" else (p_hi if r["status"] == "above_grid" else 0.0)
    a = (1 - level) / 2
    return {"auc_lo": float(np.quantile(aucs, a)), "auc_hi": float(np.quantile(aucs, 1 - a)),
            "p5_lo": float(np.quantile(p5s, a)), "p5_hi": float(np.quantile(p5s, 1 - a)),
            "p5_frac_below_grid": float(np.mean(p5s == 0.0))}


def curve_table(df: "pd.DataFrame", acc_col: str = "acc", level: float = 0.95,
                group_cols: tuple[str, ...] = ("model",)) -> "pd.DataFrame":
    """Mean accuracy with a t-interval over trials for every (model, grid value); also the non-finite rate."""
    import pandas as pd

    rows = []
    for keys, g in df.groupby(list(group_cols) + ["value"], sort=False):
        m, lo, hi = t_interval(g[acc_col].to_numpy(), level)
        rec = dict(zip(list(group_cols) + ["value"], keys if isinstance(keys, tuple) else (keys,)))
        rec.update({"mean": m, "ci_lo": lo, "ci_hi": hi, "std": float(g[acc_col].std(ddof=1)) if len(g) > 1 else 0.0,
                    "n_trials": int(len(g)),
                    "mean_frac_nonfinite": float(g["frac_nonfinite"].mean()) if "frac_nonfinite" in g else 0.0,
                    "mean_n_flips": float(g["n_flips"].mean()) if "n_flips" in g else float("nan")})
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_fault_trials(df: "pd.DataFrame", p_grid: list[float], report_p: list[float], n_boot: int, seed: int,
                           acc_col: str = "acc", drop: float = 0.05, p_lo: float = 1e-4, p_hi: float = 0.4,
                           level: float = 0.95) -> "pd.DataFrame":
    """Per model: clean accuracy, p@5 (discrete, interpolated, bootstrap CI), robustness AUC (with CI), and the mean
    accuracy with a t-interval at each reported p. ``df`` has one row per (model, value=p, trial)."""
    import pandas as pd

    grid = np.asarray(p_grid, dtype=np.float64)
    rows = []
    for model, g in df.groupby("model", sort=False):
        mat = g.pivot(index="value", columns="trial", values=acc_col).reindex(grid).to_numpy()
        if np.isnan(mat).any():
            raise ValueError(f"missing trials for {model}")
        mean = mat.mean(axis=1)
        r = p_at_drop(grid, mean, drop)
        boot = bootstrap_curve_metrics(mat, grid, n_boot, np.random.default_rng(seed), drop, p_lo, p_hi, level)
        row = {"model": model, "clean_acc": float(mean[0]), "p5_discrete": r["p_discrete"], "p5_interp": r["p_interp"],
               "p5_status": r["status"], "auc": robustness_auc(grid, mean, p_lo, p_hi), **boot,
               "n_trials": int(mat.shape[1])}
        for p in report_p:
            i = int(np.flatnonzero(np.isclose(grid, p))[0])
            m, lo, hi = t_interval(mat[i], level)
            row[f"acc_at_{p:g}"] = m
            row[f"acc_at_{p:g}_lo"] = lo
            row[f"acc_at_{p:g}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)
