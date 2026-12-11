"""Bit-flip engine: known answers, invertibility, flip rates, and model-level injection."""

import numpy as np
import pytest

from hdfault.faults import (choose_values, flip_bipolar, flip_random_bits, inject_bit_in_values, inject_random,
                            uint_view, xor_bits_inplace)
from hdfault.quantize import store_model


def popcount_diff(a: np.ndarray, b: np.ndarray) -> int:
    """Number of differing bits between two arrays of the same dtype."""
    ua, nb = uint_view(np.ascontiguousarray(a).reshape(-1))
    ub, _ = uint_view(np.ascontiguousarray(b).reshape(-1))
    x = (ua ^ ub).astype(np.uint64)
    return int(sum(((x >> np.uint64(i)) & np.uint64(1)).sum() for i in range(nb)))


def test_flip_bit30_of_float32_001_gives_3p4e36():
    a = np.array([0.01], dtype=np.float32)
    xor_bits_inplace(a, np.array([0]), np.array([30]))
    assert 3.3e36 < float(a[0]) < 3.5e36


def test_flip_bit31_of_float32_flips_sign():
    a = np.array([0.25, -1.5], dtype=np.float32)
    xor_bits_inplace(a, np.array([0, 1]), np.array([31, 31]))
    assert a.tolist() == [-0.25, 1.5]


def test_flip_bit7_of_int8_5_gives_minus123():
    a = np.array([5], dtype=np.int8)
    xor_bits_inplace(a, np.array([0]), np.array([7]))
    assert int(a[0]) == -123


def test_xor_twice_restores_original():
    rng = np.random.default_rng(0)
    for dtype, nb in [(np.float32, 32), (np.int8, 8)]:
        a = (rng.standard_normal(1000) * 50).astype(dtype)
        b = a.copy()
        vals = rng.integers(0, a.size, 300)
        bits = rng.integers(0, nb, 300)
        xor_bits_inplace(b, vals, bits)
        xor_bits_inplace(b, vals, bits)
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.mark.parametrize("dtype", [np.float32, np.int8])
def test_p_zero_changes_nothing(dtype):
    a = np.arange(-50, 50).astype(dtype)
    out, k = flip_random_bits(a, 0.0, np.random.default_rng(1))
    assert k == 0 and np.array_equal(out.view(np.uint8), a.view(np.uint8))
    assert out is not a


@pytest.mark.parametrize("dtype", [np.float32, np.int8])
@pytest.mark.parametrize("p", [1e-3, 0.01, 0.05, 0.3])
def test_observed_flip_fraction_matches_p(dtype, p):
    rng = np.random.default_rng(42)
    a = rng.standard_normal(20000).astype(dtype)
    out, k = flip_random_bits(a, p, rng)
    nb = 32 if dtype == np.float32 else 8
    m = a.size * nb
    assert popcount_diff(a, out) == k
    sd = np.sqrt(m * p * (1 - p))
    assert abs(k - m * p) < 5 * sd


def test_dense_path_hits_every_bit_position_equally():
    rng = np.random.default_rng(3)
    a = np.zeros(40000, dtype=np.float32)
    out, _ = flip_random_bits(a, 0.2, rng)  # dense path (p >= 0.02)
    u, _ = uint_view(out)
    freq = np.array([((u >> np.uint32(i)) & np.uint32(1)).mean() for i in range(32)])
    assert np.all(np.abs(freq - 0.2) < 0.02)


def test_sparse_and_dense_paths_agree_in_rate():
    rng = np.random.default_rng(5)
    a = np.zeros(50000, dtype=np.int8)
    _, k_sparse = flip_random_bits(a, 0.019, rng, sparse_max_p=0.02)
    _, k_dense = flip_random_bits(a, 0.019, rng, sparse_max_p=0.0)
    m = a.size * 8
    sd = np.sqrt(m * 0.019 * 0.981)
    assert abs(k_sparse - m * 0.019) < 5 * sd and abs(k_dense - m * 0.019) < 5 * sd


def test_flip_bipolar_rate_and_values():
    rng = np.random.default_rng(7)
    c = np.ones(100000, dtype=np.int8)
    for p in (1e-3, 0.1, 0.4):
        out, k = flip_bipolar(c, p, rng)
        assert set(np.unique(out)) <= {-1, 1}
        assert int((out == -1).sum()) == k
        assert abs(k - c.size * p) < 5 * np.sqrt(c.size * p * (1 - p))


def test_inject_random_keeps_scales_and_counts_flips():
    rng = np.random.default_rng(11)
    params = {"W": rng.standard_normal((6, 50)), "b": rng.standard_normal(6)}
    m8 = store_model("lr", "linear", "int8", params)
    faulty, k = inject_random(m8, 0.05, rng)
    assert faulty.scales == m8.scales
    assert k == sum(popcount_diff(m8.tensors[n], faulty.tensors[n]) for n in params)
    assert all(np.array_equal(m8.tensors[n], store_model("lr", "linear", "int8", params).tensors[n]) for n in params)


def test_choose_values_distinct_and_in_range():
    rng = np.random.default_rng(13)
    m = store_model("mlp", "mlp", "float32", {"W1": np.zeros((10, 4)), "b1": np.zeros(4), "W2": np.zeros((4, 6)),
                                               "b2": np.zeros(6)})
    picks = choose_values(m, 30, rng)
    assert sum(v.size for v in picks.values()) == 30
    for name, idx in picks.items():
        assert idx.size == np.unique(idx).size and (idx < m.tensors[name].size).all()


@pytest.mark.parametrize("fmt,bit", [("float32", 30), ("float32", 31), ("int8", 7), ("binary", 0)])
def test_inject_bit_in_values_flips_exactly_n_values(fmt, bit):
    rng = np.random.default_rng(17)
    if fmt == "binary":
        params = {"prototypes": np.where(rng.random((6, 1000)) < 0.5, -1, 1)}
        m = store_model("hdc", "hdc_bin", fmt, params)
    else:
        params = {"W": rng.standard_normal((6, 200)) * 0.1, "b": rng.standard_normal(6) * 0.1}
        m = store_model("lr", "linear", fmt, params)
    faulty = inject_bit_in_values(m, bit, 25, rng)
    changed = sum(int((m.tensors[n] != faulty.tensors[n]).sum()) for n in m.tensors)
    assert changed == 25
    if fmt != "binary":
        assert sum(popcount_diff(m.tensors[n], faulty.tensors[n]) for n in m.tensors) == 25
