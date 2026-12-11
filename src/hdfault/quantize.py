"""Storage formats: float32, symmetric per-tensor int8, and 1-bit (binary HDC prototypes).

A model in memory is a ``StoredModel``: named tensors in one storage format. Faults hit only these tensors.
Quantization scales are protected (never faulted), as are the HDC centering vector and the code itself.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BITS_PER_VALUE: dict[str, int] = {"float32": 32, "int8": 8, "binary": 1}
KINDS = ("centroid", "linear", "mlp", "hdc_bin", "hdc_int8")


def quantize_int8(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor int8: s = max|w| / 127, q = clip(round(w / s), -127, 127).

    Returns (q as int8, s). A zero tensor gets s = 1 so that dequantization stays defined.
    """
    w = np.asarray(w, dtype=np.float64)
    max_abs = float(np.max(np.abs(w))) if w.size else 0.0
    s = max_abs / 127.0 if max_abs > 0 else 1.0
    q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
    return q, s


def dequantize_int8(q: np.ndarray, s: float) -> np.ndarray:
    """w' = q * s in float64."""
    return q.astype(np.float64) * float(s)


@dataclass
class StoredModel:
    """The stored parameters of one model in one storage format.

    kind:    'centroid' (nearest centroid), 'linear' (W, b), 'mlp' (W1, b1, W2, b2),
             'hdc_bin' (+-1 prototypes, 1 bit each), 'hdc_int8' (int8 prototypes, cosine inference)
    fmt:     'float32', 'int8', or 'binary'
    tensors: name -> stored array (float32, int8, or int8 in {-1, +1} for 'binary')
    scales:  name -> protected float scale (int8 tensors only)
    """

    name: str
    kind: str
    fmt: str
    tensors: dict[str, np.ndarray]
    scales: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind}")
        if self.fmt not in BITS_PER_VALUE:
            raise ValueError(f"unknown format {self.fmt}")

    @property
    def bits_per_value(self) -> int:
        """Bits per stored value in this format."""
        return BITS_PER_VALUE[self.fmt]

    def n_values(self) -> int:
        """Number of stored parameter values (scales excluded: they are protected)."""
        return int(sum(t.size for t in self.tensors.values()))

    def n_bits(self) -> int:
        """Total stored bits M that the fault model can hit."""
        return self.n_values() * self.bits_per_value

    def replace_tensors(self, tensors: dict[str, np.ndarray]) -> "StoredModel":
        """A copy of this model with new stored tensors (scales and metadata kept)."""
        return StoredModel(self.name, self.kind, self.fmt, tensors, dict(self.scales), copy.deepcopy(self.meta))

    def dequantized(self) -> dict[str, np.ndarray]:
        """The values inference uses, in float64 ('exact' arithmetic on the stored values)."""
        out = {}
        for k, t in self.tensors.items():
            if self.fmt == "float32":
                with np.errstate(invalid="ignore"):     # flipped bits can form signaling NaNs; the cast quiets them
                    out[k] = t.astype(np.float64)
            elif self.fmt == "int8":
                out[k] = dequantize_int8(t, self.scales[k])
            else:  # binary: already +-1
                out[k] = t.astype(np.float64)
        return out


def store_model(name: str, kind: str, fmt: str, params: dict[str, np.ndarray],
                meta: dict[str, Any] | None = None) -> StoredModel:
    """Put float parameters into a storage format.

    float32: cast each tensor to contiguous float32. int8: quantize each tensor with its own scale.
    binary:  parameters must already be +-1 (HDC prototypes); stored as int8 +-1, counted as 1 bit each.
    """
    meta = dict(meta or {})
    tensors: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}
    for k, v in params.items():
        if fmt == "float32":
            tensors[k] = np.ascontiguousarray(v, dtype=np.float32)
        elif fmt == "int8":
            q, s = quantize_int8(v)
            tensors[k] = np.ascontiguousarray(q)
            scales[k] = s
        elif fmt == "binary":
            vv = np.asarray(v)
            if not np.all(np.isin(vv, (-1, 1))):
                raise ValueError("binary storage needs +-1 values")
            tensors[k] = np.ascontiguousarray(vv, dtype=np.int8)
        else:
            raise ValueError(f"unknown format {fmt}")
    return StoredModel(name=name, kind=kind, fmt=fmt, tensors=tensors, scales=scales, meta=meta)
