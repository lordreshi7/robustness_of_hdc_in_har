"""HDC identities, encoder, training, retraining, 8-bit inference, and the E3 flip formula."""

import numpy as np

from hdfault import hdc


def rand_bipolar(rng, shape):
    return np.where(rng.random(shape) < 0.5, -1, 1).astype(np.int8)


def test_hamming_identities():
    rng = np.random.default_rng(0)
    D = 1000
    a, b = rand_bipolar(rng, D), rand_bipolar(rng, D)
    ham = int((a != b).sum())
    dot = int(a.astype(int) @ b.astype(int))
    assert hdc.hamming_from_dot(dot, D) == ham
    assert int(((a.astype(int) - b.astype(int)) ** 2).sum()) == 4 * ham


def test_sign_of_zero_is_plus_one_and_prototype_ties():
    assert hdc.sgn_int8(np.array([0.0, -0.0, -1e-9, 2.0])).tolist() == [1, 1, -1, 1]
    S = np.array([[0, -3, 5]], dtype=np.int32)
    assert hdc.prototypes(S).tolist() == [[1, -1, 1]]


def test_encoder_matches_direct_formula_and_is_nested():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (300, 40))
    P = hdc.make_projection(512, 40, seed=3)
    enc = hdc.HDCEncoder(P).fit(X)
    H = enc.encode(X, batch=64)
    direct = np.where((X - X.mean(0)) @ P.astype(float).T >= 0, 1, -1)
    assert np.mean(H == direct) > 0.9999
    small = hdc.HDCEncoder(P[:128]).fit(X).encode(X)
    assert np.array_equal(small, H[:, :128])


def test_projection_is_balanced_and_deterministic():
    P1 = hdc.make_projection(2000, 561, seed=9)
    P2 = hdc.make_projection(2000, 561, seed=9)
    assert np.array_equal(P1, P2) and set(np.unique(P1)) == {-1, 1}
    assert abs(P1.mean()) < 0.01


def test_class_sums_and_prediction_on_separable_toy_data():
    rng = np.random.default_rng(2)
    D, n = 2000, 600
    centers = rand_bipolar(rng, (6, D))
    y = rng.integers(0, 6, n)
    noise = rng.random((n, D)) < 0.3
    H = np.where(noise, -centers[y], centers[y]).astype(np.int8)
    S = hdc.class_sums(H, y)
    assert S.dtype == np.int32 and S.shape == (6, D)
    C = hdc.prototypes(S)
    assert np.mean(hdc.predict(H, C) == y) > 0.99


def test_retraining_update_rule_one_batch():
    # two classes, D = 4; window x is misclassified -> S_true += h, S_pred -= h
    H = np.array([[1, 1, -1, -1]], dtype=np.int8)
    y = np.array([0])
    S = np.array([[-5, -5, 5, 5], [5, 5, -5, -5]], dtype=np.int32)  # predicts class 1
    gen = hdc.retrain_epochs(H, y, S.copy(), n_epochs=1, batch_size=256, rng=np.random.default_rng(0))
    _, S1, mistakes = next(gen)
    assert mistakes == 1
    assert S1.tolist() == [[-4, -4, 4, 4], [4, 4, -4, -4]]


def test_retraining_does_not_hurt_training_accuracy_on_overlapping_data():
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(m, 1.0, (150, 20)) for m in np.linspace(-1, 1, 6)])
    y = np.repeat(np.arange(6), 150)
    P = hdc.make_projection(1000, 20, seed=1)
    H = hdc.HDCEncoder(P).fit(X).encode(X)
    S = hdc.class_sums(H, y)
    acc0 = np.mean(hdc.predict(H, hdc.prototypes(S)) == y)
    last = None
    for _, S_e, _ in hdc.retrain_epochs(H, y, S, n_epochs=10, batch_size=64, rng=np.random.default_rng(0)):
        last = S_e
    acc10 = np.mean(hdc.predict(H, hdc.prototypes(last)) == y)
    assert acc10 >= acc0 - 0.01


def test_cosine_scores_and_scale_invariance():
    rng = np.random.default_rng(5)
    H = rand_bipolar(rng, (50, 300))
    Q = rng.integers(-127, 128, (6, 300)).astype(np.int8)
    cos = hdc.cosine_scores(H, Q)
    manual = (H.astype(float) @ Q.astype(float).T) / (np.sqrt(300) * np.linalg.norm(Q.astype(float), axis=1))
    assert np.allclose(cos, manual)
    Q0 = Q.copy()
    Q0[2] = 0
    assert np.all(hdc.cosine_scores(H, Q0)[:, 2] == 0)


def test_flip_formula_mean_and_variance():
    """E[Ham'] = Ham (1 - 2p) + D p and Var = D p (1 - p) when prototype bits flip with prob p."""
    rng = np.random.default_rng(6)
    D, p = 2000, 0.1
    q, c = rand_bipolar(rng, D), rand_bipolar(rng, D)
    ham = int((q != c).sum())
    flips = rng.random((4000, D)) < p
    ham_f = ((q[None, :] != np.where(flips, -c[None, :], c[None, :])).sum(axis=1)).astype(float)
    assert abs(ham_f.mean() - (ham * (1 - 2 * p) + D * p)) < 1.0
    assert abs(ham_f.var() / (D * p * (1 - p)) - 1) < 0.08


def test_lifted_mean_scores_equal_euclidean_nearest_mean():
    rng = np.random.default_rng(8)
    X = np.vstack([rng.normal(m, 1.0, (80, 12)) for m in np.linspace(-1, 1, 6)])
    y = np.repeat(np.arange(6), 80)
    H = hdc.HDCEncoder(hdc.make_projection(500, 12, 2)).fit(X).encode(X)
    M = np.stack([H[y == c].mean(0) for c in range(6)]).astype(float)
    euclid = -((H[:, None, :].astype(float) - M[None]) ** 2).sum(-1)
    assert np.array_equal(np.argmax(hdc.lifted_mean_scores(H, y, H), 1), np.argmax(euclid, 1))


def test_kernel_limit_matches_large_D_lifting():
    rng = np.random.default_rng(9)
    X = np.vstack([rng.normal(m, 1.0, (100, 20)) for m in np.linspace(-1, 1, 6)])
    y = np.repeat(np.arange(6), 100)
    enc = hdc.HDCEncoder(hdc.make_projection(20000, 20, 3)).fit(X)
    H = enc.encode(X)
    lifted = np.argmax(hdc.lifted_mean_scores(H, y, H), 1)
    kernel = np.argmax(hdc.arccos_kernel_mean_scores(X, y, X, enc.mu), 1)
    assert np.mean(lifted == kernel) > 0.95
