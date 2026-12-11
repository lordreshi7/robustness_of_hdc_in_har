"""Scoring stored (possibly faulty) models, the non-finite rule, metrics, and fault-trial loops.

Non-finite rule (main): if a window's score vector contains NaN or +-Inf, its prediction counts as wrong.
Lenient variant (sensitivity check): NaN scores never win, +-Inf are ordered as IEEE numbers, and a window whose
scores are all NaN counts as wrong.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np
from sklearn.metrics import f1_score

from . import baselines, hdc
from .faults import inject_random
from .quantize import StoredModel
from .utils import trial_seed


def model_scores(model: StoredModel, X: np.ndarray | None = None, H: np.ndarray | None = None) -> np.ndarray:
    """Class scores (n x 6, float64) of a stored model. HDC models take hypervectors H, the others raw X."""
    if model.kind in ("hdc_bin", "hdc_int8"):
        if H is None:
            raise ValueError("HDC models need encoded hypervectors H")
        if model.kind == "hdc_bin":
            return hdc.dot_scores(H, model.tensors["prototypes"])
        # int8 prototypes: the protected scale cancels in the cosine, so use the stored integers directly
        return hdc.cosine_scores(H, model.tensors["prototypes"])
    if X is None:
        raise ValueError(f"{model.kind} models need raw features X")
    p = model.dequantized()
    if model.kind == "centroid":
        return baselines.nc_scores(X, p["centroids"])
    if model.kind == "linear":
        return baselines.linear_scores(X, p["W"], p["b"])
    if model.kind == "mlp":
        return baselines.mlp_scores(X, p["W1"], p["b1"], p["W2"], p["b2"])
    raise ValueError(model.kind)


def predict_with_rule(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(strict predictions, lenient predictions, non-finite mask).

    Strict: -1 (always wrong) for any row with a NaN or +-Inf score.
    Lenient: NaN scores never win and +-Inf are ordered as IEEE numbers; a row whose scores are all NaN has no class
    to pick and counts as wrong (-1).
    """
    nonfinite = ~np.isfinite(scores).all(axis=1)
    all_nan = np.isnan(scores).all(axis=1)
    s = np.where(np.isnan(scores), -np.inf, scores)
    lenient = np.where(all_nan, -1, np.argmax(s, axis=1))
    strict = np.where(nonfinite, -1, np.argmax(s, axis=1))
    return strict, lenient, nonfinite


def accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    """Fraction of correct predictions."""
    return float(np.mean(pred == y))


def macro_f1(pred: np.ndarray, y: np.ndarray, n_classes: int = 6) -> float:
    """Unweighted mean of per-class F1 (a -1 'wrong' prediction is never a true positive)."""
    return float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def evaluate_scores(scores: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Accuracy (strict and lenient), macro-F1 (strict), and the non-finite fraction for one score matrix."""
    strict, lenient, nonfinite = predict_with_rule(scores)
    return {"acc": accuracy(strict, y), "acc_lenient": accuracy(lenient, y), "macro_f1": macro_f1(strict, y),
            "frac_nonfinite": float(nonfinite.mean())}


def run_trials(model: StoredModel, y: np.ndarray, grid: Iterable[float], n_trials: int, base_seed: int, exp_id: int,
               corrupt: Callable[[StoredModel, float, np.random.Generator], tuple[StoredModel, int]] | None = None,
               X: np.ndarray | None = None, H: np.ndarray | None = None,
               scorer: Callable[[StoredModel, np.random.Generator], np.ndarray] | None = None,
               extra: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run ``n_trials`` fault trials at every grid value. Trial t at grid index i uses seed(base, exp_id, i, t).

    ``corrupt(model, value, rng)`` returns (faulty model, number of flips); default: i.i.d. Bernoulli(p) flips.
    ``scorer(faulty_model, rng)`` overrides scoring (scenario S2 re-encodes the inputs with a faulty projection).
    """
    corrupt = corrupt or (lambda m, p, rng: inject_random(m, p, rng))
    rows = []
    for i, value in enumerate(grid):
        for t in range(n_trials):
            seed = trial_seed(base_seed, exp_id, i, t)
            rng = np.random.default_rng(seed)
            faulty, n_flips = corrupt(model, value, rng)
            scores = scorer(faulty, rng) if scorer is not None else model_scores(faulty, X=X, H=H)
            strict, lenient, nonfinite = predict_with_rule(scores)
            row = {"model": model.name, "kind": model.kind, "fmt": model.fmt, "value": float(value), "trial": t,
                   "seed": seed, "acc": accuracy(strict, y), "acc_lenient": accuracy(lenient, y),
                   "frac_nonfinite": float(nonfinite.mean()), "n_flips": int(n_flips), "n_bits": model.n_bits()}
            if extra:
                row.update(extra)
            rows.append(row)
    return rows
