"""Bit-flip fault injection.

Fault model: all stored bits b of a model form a vector in {0,1}^M. A fault pattern e has i.i.d. entries
e_i ~ Bernoulli(p), and the faulty model stores b XOR e. Flips are symmetric (0->1 and 1->0) and hit only stored
parameters. float32 values are flipped through their IEEE 754 bit pattern (uint32 view), int8 values through their
two's-complement pattern (uint8 view), and a 1-bit HDC prototype element flips sign.

For small p we draw K ~ Binomial(M, p) and pick K distinct bit positions; for large p we draw a Bernoulli mask.
Both give the same distribution of e.
"""

from __future__ import annotations

import numpy as np

from .quantize import StoredModel


def uint_view(flat: np.ndarray) -> tuple[np.ndarray, int]:
    """Unsigned-integer view of a contiguous float32 or int8 array, and its bits per value."""
    if flat.dtype == np.float32:
        return flat.view(np.uint32), 32
    if flat.dtype == np.int8:
        return flat.view(np.uint8), 8
    raise TypeError(f"bit flips need float32 or int8 storage, got {flat.dtype}")


def xor_bits_inplace(arr: np.ndarray, value_idx: np.ndarray, bit_idx: np.ndarray) -> None:
    """Flip bit ``bit_idx[j]`` of flat value ``value_idx[j]`` for every j, in place (arr must be contiguous)."""
    if not arr.flags["C_CONTIGUOUS"]:
        raise ValueError("array must be C-contiguous")
    u, nb = uint_view(arr.reshape(-1))
    bit_idx = np.asarray(bit_idx)
    if np.any(bit_idx >= nb) or np.any(bit_idx < 0):
        raise ValueError(f"bit index out of range for {nb}-bit values")
    masks = np.left_shift(np.ones(bit_idx.size, dtype=u.dtype), bit_idx.astype(u.dtype))
    np.bitwise_xor.at(u, np.asarray(value_idx, dtype=np.int64), masks)


def _bernoulli_mask(n_values: int, nb: int, p: float, rng: np.random.Generator, dtype: type) -> tuple[np.ndarray, int]:
    """One uint mask per value whose bits are i.i.d. Bernoulli(p); also returns the number of set bits."""
    bits = rng.random((n_values, nb)) < p
    packed = np.packbits(bits, axis=1, bitorder="little")          # bit j of value -> bit j of mask
    mask = np.frombuffer(packed.tobytes(), dtype="<u4" if nb == 32 else "u1").astype(dtype)
    return mask, int(bits.sum())


def flip_random_bits(arr: np.ndarray, p: float, rng: np.random.Generator,
                     sparse_max_p: float = 0.02) -> tuple[np.ndarray, int]:
    """Copy of a float32/int8 array with every stored bit flipped independently with probability p.

    Returns (faulty copy, number of flipped bits).
    """
    out = np.array(arr, copy=True, order="C")
    if p <= 0:
        return out, 0
    flat = out.reshape(-1)
    u, nb = uint_view(flat)
    n_bits = u.size * nb
    if p < sparse_max_p:
        k = int(rng.binomial(n_bits, p))
        if k == 0:
            return out, 0
        pos = rng.choice(n_bits, size=k, replace=False)
        xor_bits_inplace(flat, pos // nb, pos % nb)
        return out, k
    mask, k = _bernoulli_mask(u.size, nb, p, rng, u.dtype)
    u ^= mask
    return out, k


def flip_bipolar(arr: np.ndarray, p: float, rng: np.random.Generator,
                 sparse_max_p: float = 0.02) -> tuple[np.ndarray, int]:
    """Copy of a +-1 array (one stored bit per element) with each element's bit flipped with probability p."""
    out = np.array(arr, copy=True, order="C")
    if p <= 0:
        return out, 0
    flat = out.reshape(-1)
    if p < sparse_max_p:
        k = int(rng.binomial(flat.size, p))
        if k == 0:
            return out, 0
        pos = rng.choice(flat.size, size=k, replace=False)
        flat[pos] = -flat[pos]
        return out, k
    mask = rng.random(flat.size) < p
    flat[mask] = -flat[mask]
    return out, int(mask.sum())


def inject_random(model: StoredModel, p: float, rng: np.random.Generator,
                  sparse_max_p: float = 0.02) -> tuple[StoredModel, int]:
    """Apply the i.i.d. Bernoulli(p) fault model to every stored bit of a model (scales stay protected)."""
    new_tensors: dict[str, np.ndarray] = {}
    total = 0
    for name, t in model.tensors.items():
        if model.fmt == "binary":
            ft, k = flip_bipolar(t, p, rng, sparse_max_p)
        else:
            ft, k = flip_random_bits(t, p, rng, sparse_max_p)
        new_tensors[name] = ft
        total += k
    return model.replace_tensors(new_tensors), total


def choose_values(model: StoredModel, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Pick ``n`` distinct stored values uniformly over all tensors; returns name -> flat local indices."""
    names = list(model.tensors)
    sizes = np.array([model.tensors[k].size for k in names], dtype=np.int64)
    total = int(sizes.sum())
    if n > total:
        raise ValueError(f"cannot choose {n} of {total} stored values")
    chosen = rng.choice(total, size=n, replace=False)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out = {}
    for name, start, size in zip(names, starts, sizes):
        sel = chosen[(chosen >= start) & (chosen < start + size)] - start
        out[name] = np.sort(sel)
    return out


def inject_bit_in_values(model: StoredModel, bit: int, n_values: int, rng: np.random.Generator) -> StoredModel:
    """Flip one given bit position in ``n_values`` randomly chosen stored values (E1, E2).

    For 1-bit (binary) storage the only bit is bit 0, and flipping it negates the element.
    """
    picks = choose_values(model, n_values, rng)
    new_tensors: dict[str, np.ndarray] = {}
    for name, t in model.tensors.items():
        out = np.array(t, copy=True, order="C")
        idx = picks[name]
        if idx.size:
            if model.fmt == "binary":
                if bit != 0:
                    raise ValueError("binary storage has only bit 0")
                flat = out.reshape(-1)
                flat[idx] = -flat[idx]
            else:
                xor_bits_inplace(out, idx, np.full(idx.size, bit))
        new_tensors[name] = out
    return model.replace_tensors(new_tensors)
