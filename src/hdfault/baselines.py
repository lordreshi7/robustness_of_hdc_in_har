"""Baseline classifiers, their stored parameters, and numpy forward passes used for faulty evaluation.

Every model maps x in [-1, 1]^561 to 6 class scores; the prediction is the argmax.
  nearest centroid (NC): score_c = -||x - mu_c||^2      (minimum-distance / Gaussian Bayes rule, equal priors)
  LDA, logistic regression, linear SVM: score = W x + b (W: 6 x 561, b: 6)
  MLP (one hidden ReLU layer): score = W2^T relu(W1^T x + b1) + b2
The features are already scaled to [-1, 1], so no scaler is used; faults hit the parameters the model uses.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC

N_CLASSES = 6


# ----------------------------------------------------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------------------------------------------------

def _fit_quiet(est: Any, X: np.ndarray, y: np.ndarray) -> tuple[Any, bool]:
    """Fit an estimator and report whether scikit-learn raised a ConvergenceWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        est.fit(X, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return est, converged


def fit_nc(X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Nearest centroid: the class means mu_c (6 x 561)."""
    return {"centroids": np.stack([X[y == c].mean(axis=0) for c in range(N_CLASSES)])}


def make_estimator(model: str, hp: dict[str, Any], seed: int, max_iter: int | None = None) -> Any:
    """Build an unfitted scikit-learn estimator for one baseline and hyperparameter setting."""
    if model == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=hp["shrinkage"])
    if model == "lr":
        return LogisticRegression(C=hp["C"], solver="lbfgs", max_iter=max_iter or 5000)
    if model == "svm":
        return LinearSVC(C=hp["C"], max_iter=max_iter or 10000, dual="auto", random_state=seed)
    if model == "mlp":
        return MLPClassifier(hidden_layer_sizes=(hp["H"],), alpha=hp["alpha"], solver="adam",
                             max_iter=max_iter or 300, random_state=seed)
    if model == "rbf_svm":
        return SVC(kernel="rbf", C=hp["C"], gamma=hp["gamma"], decision_function_shape="ovr")
    raise ValueError(f"unknown model {model}")


def fit_estimator(model: str, hp: dict[str, Any], X: np.ndarray, y: np.ndarray, seed: int,
                  max_iter: int | None = None) -> tuple[Any, bool]:
    """Fit one baseline; returns (estimator, converged flag)."""
    return _fit_quiet(make_estimator(model, hp, seed, max_iter), X, y)


def estimator_params(model: str, est: Any) -> tuple[str, dict[str, np.ndarray]]:
    """The parameters a baseline stores, in float64: (kind, tensors)."""
    if model in ("lda", "lr", "svm"):
        return "linear", {"W": np.asarray(est.coef_, dtype=np.float64),
                          "b": np.asarray(est.intercept_, dtype=np.float64)}
    if model == "mlp":
        return "mlp", {"W1": np.asarray(est.coefs_[0], dtype=np.float64),
                       "b1": np.asarray(est.intercepts_[0], dtype=np.float64),
                       "W2": np.asarray(est.coefs_[1], dtype=np.float64),
                       "b2": np.asarray(est.intercepts_[1], dtype=np.float64)}
    raise ValueError(f"no stored-parameter view for {model}")


# ----------------------------------------------------------------------------------------------------------------------
# Forward passes (float64, written by us so that faulty parameters can be evaluated)
# ----------------------------------------------------------------------------------------------------------------------

def nc_scores(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """-||x - mu_c||^2 for every window and class (direct form, so Inf/NaN in a centroid propagate plainly)."""
    X = np.asarray(X, dtype=np.float64)
    out = np.empty((X.shape[0], centroids.shape[0]), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for c in range(centroids.shape[0]):
            diff = X - centroids[c]
            out[:, c] = -np.einsum("ij,ij->i", diff, diff)
    return out


def linear_scores(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """W x + b for every window (float64)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(X, dtype=np.float64) @ W.T + b


def mlp_scores(X: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """One-hidden-layer ReLU network: same operation order as scikit-learn's forward pass (float64)."""
    with np.errstate(over="ignore", invalid="ignore"):
        hidden = np.asarray(X, dtype=np.float64) @ W1
        hidden += b1
        np.maximum(hidden, 0, out=hidden)
        out = hidden @ W2
        out += b2
    return out
