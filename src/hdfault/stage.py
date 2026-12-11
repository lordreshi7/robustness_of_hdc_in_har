"""The final stage: data context, refitting the selected models, and building their stored versions.

Two modes share the same code path:
  final       train = all 7,352 training windows, test = the official test split (guarded, logged)
  validation  train = folds 1-6, test = validation fold 0 (a pseudo-test set for debugging; outputs in results/debug)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import baselines, hdc
from .data import load_test, load_train
from .quantize import StoredModel, store_model
from .splits import fold_indices, load_folds
from .utils import ROOT, ensure_dir, load_json, trial_seed

FINAL_RETRAIN_KEY = 1000   # retraining shuffle seed key for the final fit (folds use keys 0..6)


@dataclass
class Stage:
    """Data and output folder for one run of a final-stage script."""

    mode: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    subjects_test: np.ndarray
    out_dir: Path


def get_stage(final: bool, validation: bool, purpose: str, script: str) -> Stage:
    """Build the stage context. Exactly one of ``final`` / ``validation`` must be set."""
    if final == validation:
        raise SystemExit("Run with --final (official test set, logged) or --validation (debug on fold 0).")
    tr = load_train()
    if final:
        te = load_test(final=True, purpose=purpose, script=script)
        return Stage("final", tr.X, tr.y, te.X, te.y, te.subjects, ensure_dir(ROOT / "results" / "final"))
    folds = load_folds(ROOT / "results" / "splits")
    fit_idx, val_idx = fold_indices(tr.subjects, folds)[0]
    return Stage("validation", tr.X[fit_idx], tr.y[fit_idx], tr.X[val_idx], tr.y[val_idx], tr.subjects[val_idx],
                 ensure_dir(ROOT / "results" / "debug"))


def selection() -> dict[str, Any]:
    """The choices fixed by validation (scripts/01_tune.py)."""
    return load_json(ROOT / "results" / "tuning" / "selection_summary.json")


def hdc_dims(sel: dict[str, Any], cfg: dict[str, Any]) -> dict[str, list[int]]:
    """D values for each HDC role: the sweep, the 8-bit control, and the no-retraining control."""
    focus = sorted({int(sel["D_star"]), int(cfg["hdc"]["D_flagship"])})
    return {"sweep": [int(d) for d in cfg["hdc"]["D_grid"]], "focus": focus}


def master_projection(cfg: dict[str, Any], seed: int | None = None) -> np.ndarray:
    """The master +-1 projection (largest D in the sweep)."""
    return hdc.make_projection(max(cfg["hdc"]["D_grid"]), cfg["data"]["n_features"],
                               cfg["seeds"]["projection"] if seed is None else seed)


def fit_hdc(X: np.ndarray, y: np.ndarray, P: np.ndarray, epochs: int, cfg: dict[str, Any],
            retrain_seed: int) -> dict[str, Any]:
    """Fit the encoder centering, the class sums, and retrain for ``epochs`` epochs. Returns sums and timings."""
    t0 = time.perf_counter()
    enc = hdc.HDCEncoder(P).fit(X)
    H = enc.encode(X, batch=cfg["hdc"]["encode_batch"])
    S0 = hdc.class_sums(H, y)
    t_single = time.perf_counter() - t0
    S = S0.copy()
    if epochs > 0:
        rng = np.random.default_rng(retrain_seed)
        for _, S_e, _ in hdc.retrain_epochs(H, y, S0.copy(), epochs, cfg["hdc"]["batch_size"], rng):
            S = S_e
    return {"mu": enc.mu, "S0": S0, "S": S, "epochs": epochs, "train_s": time.perf_counter() - t0,
            "train_single_pass_s": t_single}


def fit_final_models(stage: Stage, sel: dict[str, Any], cfg: dict[str, Any], log=print) -> dict[str, Any]:
    """Refit every selected configuration on the stage's training data and save the parameters (npz + json)."""
    model_dir = ensure_dir(stage.out_dir / "models")
    master = master_projection(cfg)
    info: dict[str, Any] = {"hdc": {}, "baselines": {}}
    for D in hdc_dims(sel, cfg)["sweep"]:
        E = int(sel["hdc_epochs"][str(D)] if str(D) in sel["hdc_epochs"] else sel["hdc_epochs"][D])
        res = fit_hdc(stage.X_train, stage.y_train, master[:D], E, cfg,
                      trial_seed(cfg["seeds"]["hdc_retrain"], D, FINAL_RETRAIN_KEY))
        np.savez(model_dir / f"hdc_D{D}.npz", mu=res["mu"], S0=res["S0"], S=res["S"], epochs=E, D=D)
        info["hdc"][str(D)] = {"epochs": E, "train_s": res["train_s"], "train_single_pass_s": res["train_single_pass_s"]}
        log(f"  HDC D={D:>6} E={E:>2}: {res['train_s']:.2f} s")
    X, y = stage.X_train, stage.y_train
    t0 = time.perf_counter()
    cents = baselines.fit_nc(X, y)["centroids"]
    info["baselines"]["nc"] = {"hp": {}, "train_s": time.perf_counter() - t0, "converged": True}
    np.savez(model_dir / "nc.npz", centroids=cents)
    max_iter = {"lr": cfg["baselines"]["lr"]["max_iter"], "svm": cfg["baselines"]["svm"]["max_iter"],
                "mlp": cfg["baselines"]["mlp"]["max_iter"]}
    for model in ("lda", "lr", "svm", "mlp", "rbf_svm"):
        hp = sel["baselines"][model]["hp"]
        t0 = time.perf_counter()
        est, converged = baselines.fit_estimator(model, hp, X, y, seed=cfg["seeds"]["model"],
                                                 max_iter=max_iter.get(model))
        train_s = time.perf_counter() - t0
        info["baselines"][model] = {"hp": hp, "train_s": train_s, "converged": converged}
        if model == "rbf_svm":
            import pickle
            with open(model_dir / "rbf_svm.pkl", "wb") as fh:
                pickle.dump(est, fh)
            info["baselines"][model]["n_support"] = int(est.support_vectors_.shape[0])
        else:
            _, params = baselines.estimator_params(model, est)
            np.savez(model_dir / f"{model}.npz", **params)
        log(f"  {model:7s} {json.dumps(hp):32s} {train_s:6.2f} s converged={converged}")
    with open(model_dir / "fit_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    return info


def load_params(stage_dir: Path, name: str) -> dict[str, np.ndarray]:
    """Load the saved parameters of one final model."""
    z = np.load(stage_dir / "models" / f"{name}.npz")
    return {k: z[k] for k in z.files}


def build_stored_models(stage_dir: Path, sel: dict[str, Any], cfg: dict[str, Any]) -> dict[str, StoredModel]:
    """Every stored model of the comparison, keyed by a stable name.

    hdc_bin_D{D}      binary HDC (retrained), every D of the sweep
    hdc_bin_e0_D{D}   binary HDC without retraining (pure lifting + nearest mean), focus D values
    hdc_int8_D{D}     8-bit HDC from the same retrained sums, focus D values
    {nc,lda,lr,svm,mlp}_{float32,int8}
    """
    dims = hdc_dims(sel, cfg)
    models: dict[str, StoredModel] = {}
    for D in dims["sweep"]:
        p = load_params(stage_dir, f"hdc_D{D}")
        meta = {"D": D, "epochs": int(p["epochs"]), "family": "hdc_bin"}
        models[f"hdc_bin_D{D}"] = store_model(f"hdc_bin_D{D}", "hdc_bin", "binary",
                                              {"prototypes": hdc.prototypes(p["S"])}, meta)
        if D in dims["focus"]:
            models[f"hdc_bin_e0_D{D}"] = store_model(f"hdc_bin_e0_D{D}", "hdc_bin", "binary",
                                                     {"prototypes": hdc.prototypes(p["S0"])},
                                                     {"D": D, "epochs": 0, "family": "hdc_bin"})
            models[f"hdc_int8_D{D}"] = store_model(f"hdc_int8_D{D}", "hdc_int8", "int8", {"prototypes": p["S"]},
                                                   {"D": D, "epochs": int(p["epochs"]), "family": "hdc_int8"})
    for fam in ("nc", "lda", "lr", "svm", "mlp"):
        p = load_params(stage_dir, fam)
        kind = "centroid" if fam == "nc" else ("mlp" if fam == "mlp" else "linear")
        for fmt in ("float32", "int8"):
            models[f"{fam}_{fmt}"] = store_model(f"{fam}_{fmt}", kind, fmt, p,
                                                 {"family": fam, "hp": sel["baselines"][fam]["hp"]})
    return models


def hdc_mu(stage_dir: Path, D: int) -> np.ndarray:
    """Centering vector of the final HDC model at dimension D."""
    return load_params(stage_dir, f"hdc_D{D}")["mu"]


def encode(X: np.ndarray, mu: np.ndarray, P: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Hypervectors of X with a given centering vector and projection (int8 +-1)."""
    enc = hdc.HDCEncoder(P)
    enc.mu = mu
    return enc.encode(X, batch=cfg["hdc"]["encode_batch"])
