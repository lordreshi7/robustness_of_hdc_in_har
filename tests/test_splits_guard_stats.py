"""Volunteer-wise folds, the test-set guard, the non-finite rule, and the summary statistics."""

import numpy as np
import pytest

from hdfault import stats
from hdfault.data import load_test
from hdfault.evaluate import predict_with_rule
from hdfault.splits import fold_indices, make_subject_folds

TRAIN_IDS = [1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30]


def test_folds_are_disjoint_complete_and_deterministic():
    subjects = np.repeat(TRAIN_IDS, 10)
    folds = make_subject_folds(subjects, 7, seed=5644)
    assert len(folds) == 7 and all(len(f) == 3 for f in folds)
    flat = [s for f in folds for s in f]
    assert sorted(flat) == TRAIN_IDS
    assert folds == make_subject_folds(subjects, 7, seed=5644)
    for fit_idx, val_idx in fold_indices(subjects, folds):
        assert not set(subjects[fit_idx]) & set(subjects[val_idx])
        assert fit_idx.size + val_idx.size == subjects.size


def test_test_loader_is_locked_without_final(tmp_path):
    with pytest.raises(PermissionError):
        load_test()
    with pytest.raises(ValueError):
        load_test(final=True, purpose="", log_path=tmp_path / "log.txt")


def test_test_loader_logs_access(tmp_path):
    """Uses a tiny fake dataset folder, so the real test split is never read by the test suite."""
    fake = tmp_path / "fake"
    (fake / "test").mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.savetxt(fake / "test" / "X_test.txt", rng.uniform(-1, 1, (3, 561)))
    np.savetxt(fake / "test" / "y_test.txt", np.array([1, 2, 6]), fmt="%d")
    np.savetxt(fake / "test" / "subject_test.txt", np.array([2, 2, 4]), fmt="%d")
    log = tmp_path / "log.txt"
    te = load_test(final=True, purpose="unit test of the guard", script="tests", dataset_dir=fake, log_path=log)
    assert te.X.shape == (3, 561) and te.y.tolist() == [0, 1, 5]
    assert "unit test of the guard" in log.read_text()


def test_nonfinite_rule():
    scores = np.array([[0.0, 1.0, 2.0], [np.nan, 5.0, 1.0], [np.inf, 0.0, 1.0], [-np.inf, 2.0, 1.0],
                       [np.nan, np.nan, np.nan]])
    strict, lenient, nonfinite = predict_with_rule(scores)
    assert nonfinite.tolist() == [False, True, True, True, True]
    assert strict.tolist() == [2, -1, -1, -1, -1]
    assert lenient.tolist() == [2, 1, 0, 1, -1]


def test_bootstrap_p5_interval_keeps_below_grid_resamples():
    p = np.array([0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4])
    rng = np.random.default_rng(0)
    # clean 0.9; at 1e-5 half the trials are far below the 5-pp threshold, so many resamples fail below the grid
    acc = np.tile(np.array([0.9, 0.9, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])[:, None], (1, 30)).astype(float)
    acc[1, :15] = 0.7
    r = stats.bootstrap_curve_metrics(acc, p, 400, rng)
    assert r["p5_frac_below_grid"] > 0.2 and r["p5_lo"] == 0.0


def test_p_at_drop_cases():
    p = np.array([0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1])
    assert stats.p_at_drop(p, np.full(6, 0.9))["status"] == "above_grid"
    r = stats.p_at_drop(p, np.array([0.9, 0.8, 0.9, 0.9, 0.9, 0.9]))
    assert r["status"] == "below_grid" and r["p_discrete"] == 0.0
    r = stats.p_at_drop(p, np.array([0.9, 0.9, 0.9, 0.86, 0.80, 0.5]))
    assert r["status"] == "ok" and r["p_discrete"] == 1e-3
    # crossing 0.85 halfway between 0.86 (1e-3) and 0.84 would sit at 10^-2.5; here 0.86 -> 0.80
    assert np.isclose(np.log10(r["p_interp"]), -3 + (0.86 - 0.85) / (0.86 - 0.80))
    # a later recovery does not count: the first failure decides
    r = stats.p_at_drop(p, np.array([0.9, 0.9, 0.7, 0.9, 0.9, 0.9]))
    assert r["p_discrete"] == 1e-5


def test_robustness_auc():
    p = np.array([0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4])
    assert np.isclose(stats.robustness_auc(p, np.full(10, 0.7)), 0.7)
    acc = np.where(p >= 1e-2, 0.0, 1.0)
    auc = stats.robustness_auc(p, acc)
    x = np.log10([1e-4, 1e-3, 1e-2, 0.4])
    expected = ((x[1] - x[0]) + 0.5 * (x[2] - x[1])) / (x[3] - x[0])
    assert np.isclose(auc, expected)


def test_t_interval_and_bootstrap():
    m, lo, hi = stats.t_interval(np.array([0.5, 0.5, 0.5]))
    assert m == lo == hi == 0.5
    m, lo, hi = stats.t_interval(np.array([0.1, 0.2, 0.3, 0.4]))
    assert lo < m < hi and np.isclose(m, 0.25)
    rng = np.random.default_rng(0)
    correct = rng.random(2000) < 0.9
    lo, hi = stats.bootstrap_ci(correct, 2000, rng)
    assert lo < correct.mean() < hi and hi - lo < 0.04
    groups = np.repeat(np.arange(10), 200)
    clo, chi = stats.cluster_bootstrap_ci(correct, groups, 2000, rng)
    assert clo < correct.mean() < chi


def test_mcnemar_counts():
    a = np.array([1, 1, 1, 0, 0, 1], dtype=bool)
    b = np.array([1, 0, 0, 1, 0, 1], dtype=bool)
    r = stats.mcnemar(a, b)
    assert r["b_a_right_b_wrong"] == 2 and r["c_a_wrong_b_right"] == 1 and r["n_discordant"] == 3
    assert 0 < r["p_exact"] <= 1
