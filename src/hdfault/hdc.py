"""Binary hyperdimensional computing (HDC) classifier.

Encoder:   h(x) = sgn(P (x - mu)) in {-1,+1}^D, with P in {-1,+1}^{D x 561} i.i.d. uniform (fixed seed), mu the mean
           of the fitting features, and sgn(0) = +1.
Training:  S_c = sum of h(x_i) over class-c windows (int32); prototype c_c = sgn(S_c), ties to +1.
Retraining: mini-batches of 256; predict with the current prototypes; for each mistake (y, y_hat):
           S_y += h(x), S_y_hat -= h(x); recompute the prototypes after each batch (learning rate 1).
Inference: argmin_c Ham(h(x), c_c). For bipolar vectors Ham(a, b) = (D - a.b) / 2, so we take argmax_c h(x).c_c
           (np.argmax breaks ties toward the lowest class index).
8-bit variant: q = clip(round(S / s), -127, 127), s = max|S| / 127; cosine similarity between h(x) and q_c.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np


def make_projection(d_max: int, n_features: int, seed: int) -> np.ndarray:
    """Master +-1 projection matrix (d_max x n_features, int8). The encoder for D uses its first D rows."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=(d_max, n_features), dtype=np.int8) * 2 - 1).astype(np.int8)


def sgn_int8(z: np.ndarray) -> np.ndarray:
    """Sign with sgn(0) = +1, as int8 in {-1, +1}."""
    return np.where(z >= 0, 1, -1).astype(np.int8)


class HDCEncoder:
    """Random-projection sign encoder h(x) = sgn(P (x - mu))."""

    def __init__(self, projection: np.ndarray):
        if projection.dtype != np.int8:
            raise TypeError("projection must be int8 +-1")
        self.P = projection
        self.mu: np.ndarray | None = None

    @property
    def D(self) -> int:  # noqa: N802 - D is the standard symbol
        """Hypervector dimension."""
        return int(self.P.shape[0])

    def fit(self, X: np.ndarray) -> "HDCEncoder":
        """Fit the centering vector on the fitting data only."""
        self.mu = np.asarray(X, dtype=np.float64).mean(axis=0)
        return self

    def project(self, X: np.ndarray, batch: int = 1024, projection: np.ndarray | None = None) -> np.ndarray:
        """P (x - mu) in float32 (rows = windows). ``projection`` overrides P (scenario S2: faulty copy)."""
        if self.mu is None:
            raise RuntimeError("call fit() first")
        P = (self.P if projection is None else projection).astype(np.float32)
        Xc = (np.asarray(X, dtype=np.float64) - self.mu).astype(np.float32)
        out = np.empty((Xc.shape[0], P.shape[0]), dtype=np.float32)
        for start in range(0, Xc.shape[0], batch):
            out[start:start + batch] = Xc[start:start + batch] @ P.T
        return out

    def encode(self, X: np.ndarray, batch: int = 1024, projection: np.ndarray | None = None) -> np.ndarray:
        """Hypervectors h(x) as int8 +-1, shape (n, D), computed in batches to keep memory low."""
        if self.mu is None:
            raise RuntimeError("call fit() first")
        P = (self.P if projection is None else projection).astype(np.float32)
        Xc = (np.asarray(X, dtype=np.float64) - self.mu).astype(np.float32)
        H = np.empty((Xc.shape[0], P.shape[0]), dtype=np.int8)
        for start in range(0, Xc.shape[0], batch):
            H[start:start + batch] = sgn_int8(Xc[start:start + batch] @ P.T)
        return H


def class_sums(H: np.ndarray, y: np.ndarray, n_classes: int = 6) -> np.ndarray:
    """Single-pass training: S_c = sum of the class-c hypervectors (int32, shape n_classes x D)."""
    S = np.zeros((n_classes, H.shape[1]), dtype=np.int32)
    for c in range(n_classes):
        S[c] = H[y == c].sum(axis=0, dtype=np.int32)
    return S


def prototypes(S: np.ndarray) -> np.ndarray:
    """Binary prototypes c_c = sgn(S_c) with ties to +1 (int8 +-1)."""
    return sgn_int8(S)


def dot_scores(H: np.ndarray, C: np.ndarray, batch: int = 4096) -> np.ndarray:
    """h(x).c_c for all windows and classes (float64). Exact: integer values below 2^24 in float32."""
    Cf = np.asarray(C, dtype=np.float32)
    out = np.empty((H.shape[0], Cf.shape[0]), dtype=np.float64)
    for start in range(0, H.shape[0], batch):
        out[start:start + batch] = np.asarray(H[start:start + batch], dtype=np.float32) @ Cf.T
    return out


def hamming_from_dot(dot: np.ndarray, D: int) -> np.ndarray:
    """Ham(a, b) = (D - a.b) / 2 for bipolar vectors."""
    return (D - dot) / 2.0


def predict(H: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Nearest prototype in Hamming distance (= largest dot product; ties to the lowest index)."""
    return np.argmax(dot_scores(H, C), axis=1)


def retrain_epochs(H: np.ndarray, y: np.ndarray, S: np.ndarray, n_epochs: int, batch_size: int,
                   rng: np.random.Generator) -> Iterator[tuple[int, np.ndarray, int]]:
    """Perceptron-style retraining on the integer sums. Yields (epoch, S copy, mistakes in the epoch) after each epoch.

    S is updated in place as well; the yielded copy is safe to keep.
    """
    n_classes = S.shape[0]
    C = prototypes(S).astype(np.float32)
    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(H.shape[0])
        mistakes = 0
        for start in range(0, H.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            Hb = H[idx]
            yb = y[idx]
            yhat = np.argmax(Hb.astype(np.float32) @ C.T, axis=1)
            wrong = np.flatnonzero(yhat != yb)
            if wrong.size == 0:
                continue
            mistakes += int(wrong.size)
            Hw = Hb[wrong].astype(np.int32)
            yw, pw = yb[wrong], yhat[wrong]
            for c in range(n_classes):
                add = yw == c
                sub = pw == c
                if add.any():
                    S[c] += Hw[add].sum(axis=0)
                if sub.any():
                    S[c] -= Hw[sub].sum(axis=0)
            C = prototypes(S).astype(np.float32)
        yield epoch, S.copy(), mistakes


def quantize_sums(S: np.ndarray) -> tuple[np.ndarray, float]:
    """8-bit prototypes: q = clip(round(S / s), -127, 127), s = max|S| / 127 (one protected scale)."""
    from .quantize import quantize_int8

    return quantize_int8(S)


def cosine_scores(H: np.ndarray, Q: np.ndarray, batch: int = 4096) -> np.ndarray:
    """Cosine similarity between bipolar h(x) and stored prototypes Q (norms from the stored values).

    The protected scale s multiplies both numerator and norm, so it cancels; a zero prototype gets score 0.
    """
    Qf = np.asarray(Q, dtype=np.float64)
    norms = np.linalg.norm(Qf, axis=1)
    D = H.shape[1]
    dots = np.empty((H.shape[0], Qf.shape[0]), dtype=np.float64)
    Q32 = Qf.astype(np.float32)
    for start in range(0, H.shape[0], batch):
        dots[start:start + batch] = np.asarray(H[start:start + batch], dtype=np.float32) @ Q32.T
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = dots / (np.sqrt(D) * norms[None, :])
    cos[:, norms == 0] = 0.0
    return cos


def lifted_mean_scores(H_fit: np.ndarray, y_fit: np.ndarray, H: np.ndarray, n_classes: int = 6,
                       batch: int = 4096) -> np.ndarray:
    """Nearest class mean in the lifted space with real-valued means (no binarization, no retraining).

    This is the Bayes rule for isotropic Gaussian classes with equal priors applied to h(x):
    score_c = h . m_c - ||m_c||^2 / 2, where m_c is the mean hypervector of class c (||h||^2 = D is the same for all h).
    """
    M = np.stack([H_fit[y_fit == c].mean(axis=0, dtype=np.float64) for c in range(n_classes)])
    bias = 0.5 * np.sum(M ** 2, axis=1)
    M32 = M.astype(np.float32)
    out = np.empty((H.shape[0], n_classes), dtype=np.float64)
    for start in range(0, H.shape[0], batch):
        out[start:start + batch] = np.asarray(H[start:start + batch], dtype=np.float32) @ M32.T - bias
    return out


def arccos_kernel_mean_scores(X_fit: np.ndarray, y_fit: np.ndarray, X: np.ndarray, mu: np.ndarray,
                              n_classes: int = 6, batch: int = 1024) -> np.ndarray:
    """The D -> infinity limit of the lifted nearest mean, computed exactly with the kernel trick.

    For Gaussian projections, the fraction of agreeing sign bits of two centered windows tends to the degree-0
    arc-cosine kernel k(x, x') = 1 - theta(x - mu, x' - mu) / pi. The nearest class mean in that feature space scores
    score_c = mean_{i in c} k(x, x_i) - 0.5 * mean_{i, j in c} k(x_i, x_j) (k(x, x) = 1 is the same for every x).
    Our +-1 projections follow this kernel approximately (experiment E4).
    """
    def unit(Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64) - mu
        return Z / np.linalg.norm(Z, axis=1, keepdims=True)

    A, B = unit(X_fit), unit(X)
    out = np.empty((B.shape[0], n_classes), dtype=np.float64)
    for c in range(n_classes):
        Ac = A[y_fit == c]
        within = 1.0 - np.arccos(np.clip(Ac @ Ac.T, -1.0, 1.0)).mean() / np.pi
        for start in range(0, B.shape[0], batch):
            K = 1.0 - np.arccos(np.clip(B[start:start + batch] @ Ac.T, -1.0, 1.0)) / np.pi
            out[start:start + batch, c] = K.mean(axis=1) - 0.5 * within
    return out
