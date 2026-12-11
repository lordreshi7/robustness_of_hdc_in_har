"""int8 quantization and the storage-format bookkeeping."""

import numpy as np

from hdfault.quantize import dequantize_int8, quantize_int8, store_model


def test_int8_roundtrip_error_is_at_most_half_a_step():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((6, 561)) * 3
    q, s = quantize_int8(w)
    assert q.dtype == np.int8 and np.isclose(s, np.abs(w).max() / 127)
    assert np.abs(q).max() == 127 and q.min() >= -127
    assert np.max(np.abs(dequantize_int8(q, s) - w)) <= s / 2 + 1e-12


def test_int8_is_symmetric_and_handles_zero_tensor():
    q, s = quantize_int8(np.array([-2.0, 2.0, 1.0]))
    assert q.tolist() == [-127, 127, 64] or q.tolist() == [-127, 127, 63]  # round half to even
    q0, s0 = quantize_int8(np.zeros(4))
    assert s0 == 1.0 and not q0.any()


def test_twos_complement_bit_pattern():
    assert np.array([-1], dtype=np.int8).view(np.uint8)[0] == 0xFF
    assert np.array([-128], dtype=np.int8).view(np.uint8)[0] == 0x80


def test_stored_bits_per_format():
    params = {"W": np.ones((6, 561)), "b": np.ones(6)}
    assert store_model("m", "linear", "float32", params).n_bits() == 3372 * 32
    assert store_model("m", "linear", "int8", params).n_bits() == 3372 * 8
    proto = {"prototypes": np.ones((6, 1000), dtype=np.int8)}
    assert store_model("h", "hdc_bin", "binary", proto).n_bits() == 6000


def test_float32_storage_is_contiguous_and_dequantizes_to_float64():
    w = np.asfortranarray(np.random.default_rng(1).standard_normal((6, 10)))
    m = store_model("m", "linear", "float32", {"W": w, "b": np.zeros(6)})
    assert m.tensors["W"].flags["C_CONTIGUOUS"] and m.tensors["W"].dtype == np.float32
    deq = m.dequantized()["W"]
    assert deq.dtype == np.float64 and np.allclose(deq, w, atol=1e-6)
