"""Our numpy forward passes must reproduce scikit-learn's clean predictions exactly."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neighbors import NearestCentroid

from hdfault import baselines
from hdfault.data import DATASET_DIR
from hdfault.evaluate import model_scores
from hdfault.quantize import store_model


def toy_data(seed=0):
    X, y = make_classification(n_samples=900, n_features=40, n_informative=20, n_classes=6, n_clusters_per_class=1,
                               random_state=seed)
    X = X / np.abs(X).max()
    return X, y


def real_subset():
    if not (DATASET_DIR / "train" / "X_train.txt").exists():
        pytest.skip("dataset not downloaded")
    from hdfault.data import load_train
    tr = load_train()
    rng = np.random.default_rng(0)
    idx = rng.choice(tr.n, 1500, replace=False)
    return tr.X[idx], tr.y[idx]


CASES = [("lr", {"C": 1.0}), ("svm", {"C": 0.1}), ("lda", {"shrinkage": "auto"}), ("lda", {"shrinkage": None}),
         ("mlp", {"H": 32, "alpha": 1e-3})]


@pytest.mark.parametrize("data", ["toy", "real"])
@pytest.mark.parametrize("model,hp", CASES)
def test_forward_reproduces_sklearn_predictions(data, model, hp):
    X, y = toy_data() if data == "toy" else real_subset()
    est, _ = baselines.fit_estimator(model, hp, X, y, seed=0, max_iter=200 if model == "mlp" else None)
    kind, params = baselines.estimator_params(model, est)
    if kind == "linear":
        ours = baselines.linear_scores(X, params["W"], params["b"])
        assert np.allclose(ours, est.decision_function(X))
    else:
        ours = baselines.mlp_scores(X, **params)
    assert np.array_equal(np.argmax(ours, axis=1), est.predict(X))


def test_nearest_centroid_matches_sklearn():
    X, y = toy_data(1)
    params = baselines.fit_nc(X, y)
    ours = np.argmax(baselines.nc_scores(X, params["centroids"]), axis=1)
    assert np.array_equal(ours, NearestCentroid().fit(X, y).predict(X))


def test_float32_storage_keeps_clean_predictions():
    X, y = toy_data(2)
    est, _ = baselines.fit_estimator("lr", {"C": 1.0}, X, y, seed=0)
    kind, params = baselines.estimator_params("lr", est)
    m32 = store_model("lr", kind, "float32", params)
    pred = np.argmax(model_scores(m32, X=X), axis=1)
    assert np.mean(pred == est.predict(X)) > 0.999
