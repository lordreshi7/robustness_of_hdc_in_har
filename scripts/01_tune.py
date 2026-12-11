"""Validation-only tuning on 7 volunteer-wise folds of the training split. Never touches the test set.

HDC: sweep D x retraining epochs E (checkpoints of one 20-epoch run per D and fold), pick E*(D) per D, then
D* = the smallest D whose mean validation accuracy is within 0.5 pp of the best (pre-registered rule).
Baselines: grids for LDA (shrinkage), logistic regression (C), linear SVM (C), MLP (H, alpha), and the RBF-SVM
clean reference (C, gamma); nearest centroid has no hyperparameter.
Selection: mean validation accuracy, then macro-F1, then the smaller/simpler model.

Writes results/splits/*, results/tuning/{hdc_sweep,hdc_selection,baselines_cv,baseline_selection}.csv and
results/tuning/selection_summary.json.

Usage: python scripts/01_tune.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from hdfault import baselines, hdc  # noqa: E402
from hdfault.data import load_train  # noqa: E402
from hdfault.evaluate import macro_f1  # noqa: E402
from hdfault.splits import fold_indices, make_subject_folds, save_folds  # noqa: E402
from hdfault.utils import (ROOT, ensure_dir, limit_threads, load_config, record_runtime, save_json, timer,  # noqa: E402
                           trial_seed)

GRID_MODELS = ["lda", "lr", "svm", "mlp", "rbf_svm"]
MAIN_BASELINES = ["nc", "lda", "lr", "svm", "mlp"]


# ----------------------------------------------------------------------------------------------------------------------
# HDC sweep
# ----------------------------------------------------------------------------------------------------------------------

def hdc_sweep(X: np.ndarray, y: np.ndarray, folds_idx: list, cfg: dict[str, Any]) -> pd.DataFrame:
    """Validation accuracy and macro-F1 of binary HDC (and 8-bit HDC) for every D, epoch checkpoint, and fold."""
    hcfg = cfg["hdc"]
    checkpoints = sorted(hcfg["epochs_grid"])
    max_epochs = max(checkpoints)
    master = hdc.make_projection(max(hcfg["D_grid"]), X.shape[1], cfg["seeds"]["projection"])
    rows = []
    for D in hcfg["D_grid"]:
        t_d = time.perf_counter()
        for k, (fit_idx, val_idx) in enumerate(folds_idx):
            enc = hdc.HDCEncoder(master[:D]).fit(X[fit_idx])
            Hf = enc.encode(X[fit_idx], batch=hcfg["encode_batch"])
            Hv = enc.encode(X[val_idx], batch=hcfg["encode_batch"])
            yf, yv = y[fit_idx], y[val_idx]
            S = hdc.class_sums(Hf, yf)

            def record(epoch: int, S_e: np.ndarray, mistakes: int) -> None:
                pred = hdc.predict(Hv, hdc.prototypes(S_e))
                q, _ = hdc.quantize_sums(S_e)
                pred8 = np.argmax(hdc.cosine_scores(Hv, q), axis=1)
                rows.append({"D": D, "fold": k, "epochs": epoch, "val_acc": float(np.mean(pred == yv)),
                             "val_f1": macro_f1(pred, yv), "val_acc_int8": float(np.mean(pred8 == yv)),
                             "train_mistakes": mistakes})

            if 0 in checkpoints:
                record(0, S, -1)
            rng = np.random.default_rng(trial_seed(cfg["seeds"]["hdc_retrain"], D, k))
            for epoch, S_e, mistakes in hdc.retrain_epochs(Hf, yf, S.copy(), max_epochs, hcfg["batch_size"], rng):
                if epoch in checkpoints:
                    record(epoch, S_e, mistakes)
        print(f"  HDC D={D:>6}: {time.perf_counter() - t_d:5.1f} s")
    return pd.DataFrame(rows)


def nearest_mean_sweep(X: np.ndarray, y: np.ndarray, folds_idx: list, cfg: dict[str, Any]) -> pd.DataFrame:
    """The nearest-class-mean rule with and without lifting, on the validation folds (the instructor's question).

    raw          nearest centroid on the centered features (no lifting)
    lifted_real  nearest real-valued class mean of the hypervectors (lifting, no binarization, no retraining)
    lifted_sign  nearest binarized class mean = single-pass binary HDC
    kernel_limit the D -> infinity limit of lifted_real (arc-cosine kernel nearest mean)
    """
    master = hdc.make_projection(max(cfg["hdc"]["D_grid"]), X.shape[1], cfg["seeds"]["projection"])
    rows = []
    for k, (fit_idx, val_idx) in enumerate(folds_idx):
        Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]
        mu = Xf.mean(axis=0)
        cents = baselines.fit_nc(Xf, yf)["centroids"]
        for variant, D, pred in [
                ("raw", 0, np.argmax(baselines.nc_scores(Xv, cents), axis=1)),
                ("kernel_limit", -1, np.argmax(hdc.arccos_kernel_mean_scores(Xf, yf, Xv, mu), axis=1))]:
            rows.append({"variant": variant, "D": D, "fold": k, "val_acc": float(np.mean(pred == yv)),
                         "val_f1": macro_f1(pred, yv)})
        for D in cfg["hdc"]["D_grid"]:
            enc = hdc.HDCEncoder(master[:D])
            enc.mu = mu
            Hf, Hv = enc.encode(Xf), enc.encode(Xv)
            for variant, scores in [("lifted_real", hdc.lifted_mean_scores(Hf, yf, Hv)),
                                    ("lifted_sign", hdc.dot_scores(Hv, hdc.prototypes(hdc.class_sums(Hf, yf))))]:
                pred = np.argmax(scores, axis=1)
                rows.append({"variant": variant, "D": D, "fold": k, "val_acc": float(np.mean(pred == yv)),
                             "val_f1": macro_f1(pred, yv)})
    return pd.DataFrame(rows)


def select_hdc(sweep: pd.DataFrame, tol_pp: float) -> tuple[pd.DataFrame, int]:
    """E*(D) per D (accuracy, then F1, then fewer epochs), and D* by the pre-registered 0.5 pp rule."""
    agg = (sweep.groupby(["D", "epochs"])
           .agg(mean_acc=("val_acc", "mean"), std_acc=("val_acc", "std"), mean_f1=("val_f1", "mean"),
                mean_acc_int8=("val_acc_int8", "mean"), std_acc_int8=("val_acc_int8", "std"))
           .reset_index())
    best_rows = []
    for D, g in agg.groupby("D"):
        g = g.sort_values(["mean_acc", "mean_f1", "epochs"], ascending=[False, False, True])
        best_rows.append(g.iloc[0])
    sel = pd.DataFrame(best_rows).reset_index(drop=True).rename(columns={"epochs": "best_epochs"})
    no_rt = agg[agg["epochs"] == 0].set_index("D")
    sel["mean_acc_no_retrain"] = sel["D"].map(no_rt["mean_acc"])
    sel["std_acc_no_retrain"] = sel["D"].map(no_rt["std_acc"])
    best = sel["mean_acc"].max()
    sel["within_tol"] = sel["mean_acc"] >= best - tol_pp / 100.0 - 1e-12
    d_star = int(sel.loc[sel["within_tol"], "D"].min())
    sel["is_dstar"] = sel["D"] == d_star
    return sel, d_star


# ----------------------------------------------------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------------------------------------------------

def baseline_grid(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """All (model, hyperparameters) pairs to validate."""
    b = cfg["baselines"]
    grid: list[tuple[str, dict[str, Any]]] = []
    grid += [("lda", {"shrinkage": s}) for s in b["lda"]["shrinkage"]]
    grid += [("lr", {"C": float(c)}) for c in b["lr"]["C"]]
    grid += [("svm", {"C": float(c)}) for c in b["svm"]["C"]]
    grid += [("mlp", {"H": int(h), "alpha": float(a)}) for h in b["mlp"]["H"] for a in b["mlp"]["alpha"]]
    grid += [("rbf_svm", {"C": float(c), "gamma": float(g)}) for c in b["rbf_svm"]["C"] for g in b["rbf_svm"]["gamma"]]
    return grid


def _fit_eval(model: str, hp: dict[str, Any], k: int, X: np.ndarray, y: np.ndarray, fit_idx: np.ndarray,
              val_idx: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit one configuration on one fold's fitting data and score it on the fold's validation volunteers."""
    max_iter = {"lr": cfg["baselines"]["lr"]["max_iter"], "svm": cfg["baselines"]["svm"]["max_iter"],
                "mlp": cfg["baselines"]["mlp"]["max_iter"]}.get(model)
    with limit_threads(1):
        t0 = time.perf_counter()
        est, converged = baselines.fit_estimator(model, hp, X[fit_idx], y[fit_idx], seed=cfg["seeds"]["model"],
                                                 max_iter=max_iter)
        fit_s = time.perf_counter() - t0
        pred = est.predict(X[val_idx])
    n_iter = getattr(est, "n_iter_", None)
    n_iter = int(np.max(n_iter)) if n_iter is not None else None
    return {"model": model, "hp": json.dumps(hp), "fold": k, "val_acc": float(np.mean(pred == y[val_idx])),
            "val_f1": macro_f1(pred, y[val_idx]), "fit_s": fit_s, "converged": converged, "n_iter": n_iter}


def simplicity_key(model: str, hp: dict[str, Any]) -> tuple:
    """Smaller value = simpler model (used only to break exact ties)."""
    if model in ("lr", "svm"):
        return (hp["C"],)
    if model == "mlp":
        return (hp["H"], -hp["alpha"])
    if model == "rbf_svm":
        return (hp["C"], hp["gamma"])
    if model == "lda":
        order = [None, "auto", 0.1, 0.3, 0.5]
        return (order.index(hp["shrinkage"]),)
    return (0,)


def select_baselines(cv: pd.DataFrame) -> pd.DataFrame:
    """Best configuration per model by mean accuracy, then macro-F1, then simplicity."""
    agg = (cv.groupby(["model", "hp"])
           .agg(mean_acc=("val_acc", "mean"), std_acc=("val_acc", "std"), mean_f1=("val_f1", "mean"),
                mean_fit_s=("fit_s", "mean"), all_converged=("converged", "all"))
           .reset_index())
    agg["simplicity"] = [simplicity_key(m, json.loads(h)) for m, h in zip(agg["model"], agg["hp"])]
    out = []
    for model, g in agg.groupby("model"):
        g = g.assign(neg_acc=-g["mean_acc"], neg_f1=-g["mean_f1"]).sort_values(["neg_acc", "neg_f1", "simplicity"])
        out.append(g.iloc[0].drop(["neg_acc", "neg_f1"]))
    return pd.DataFrame(out).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny grids for a smoke test (results not used)")
    parser.add_argument("--nearest-mean-only", action="store_true",
                        help="only the nearest-mean analysis (validation folds; writes nearest_mean_val.csv)")
    args = parser.parse_args()
    cfg = load_config()
    out_dir = ensure_dir(ROOT / "results" / ("debug_tuning" if args.quick else "tuning"))
    if args.quick:
        cfg["hdc"]["D_grid"] = [256, 1000]
        cfg["hdc"]["epochs_grid"] = [0, 1, 2]
        cfg["baselines"]["mlp"]["H"] = [64]
        cfg["baselines"]["mlp"]["alpha"] = [0.001]
        cfg["baselines"]["rbf_svm"]["C"] = [10.0]
        cfg["baselines"]["rbf_svm"]["gamma"] = [0.01]

    start = time.perf_counter()
    with timer() as t_all:
        tr = load_train()
        folds = make_subject_folds(tr.subjects, cfg["validation"]["n_folds"], cfg["seeds"]["splits"])
        if not args.quick:
            save_folds(folds, tr.subjects, ROOT / "results" / "splits", cfg["seeds"]["splits"])
        folds_idx = fold_indices(tr.subjects, folds)
        print("Folds (volunteer IDs):", folds)

        print("Nearest-mean analysis ...")
        nm = nearest_mean_sweep(tr.X, tr.y, folds_idx, cfg)
        nm.to_csv(out_dir / "nearest_mean_val.csv", index=False)
        print(nm.groupby(["variant", "D"])["val_acc"].mean().round(4).to_string())
        if args.nearest_mean_only:
            print(f"Done in {time.perf_counter() - start:.0f} s (nearest-mean analysis only)")
            return

        print("HDC sweep ...")
        with timer() as t_h:
            sweep = hdc_sweep(tr.X, tr.y, folds_idx, cfg)
        sweep.to_csv(out_dir / "hdc_sweep.csv", index=False)
        hdc_sel, d_star = select_hdc(sweep, cfg["validation"]["dstar_tolerance_pp"])
        hdc_sel.to_csv(out_dir / "hdc_selection.csv", index=False)
        print(hdc_sel[["D", "best_epochs", "mean_acc", "std_acc", "mean_f1", "mean_acc_no_retrain",
                       "mean_acc_int8", "within_tol"]].to_string(index=False))
        print(f"D* = {d_star}   (HDC sweep {t_h['seconds']:.0f} s)")

        print("Baselines ...")
        with timer() as t_b:
            nc_rows = []
            for k, (fit_idx, val_idx) in enumerate(folds_idx):
                t0 = time.perf_counter()
                cents = baselines.fit_nc(tr.X[fit_idx], tr.y[fit_idx])["centroids"]
                fit_s = time.perf_counter() - t0
                pred = np.argmax(baselines.nc_scores(tr.X[val_idx], cents), axis=1)
                nc_rows.append({"model": "nc", "hp": "{}", "fold": k, "val_acc": float(np.mean(pred == tr.y[val_idx])),
                                "val_f1": macro_f1(pred, tr.y[val_idx]), "fit_s": fit_s, "converged": True,
                                "n_iter": None})
            jobs = [(m, hp, k, fi, vi) for (m, hp) in baseline_grid(cfg) for k, (fi, vi) in enumerate(folds_idx)]
            # longest jobs first keeps the workers busy
            jobs.sort(key=lambda j: {"rbf_svm": 0, "mlp": 1}.get(j[0], 2))
            res = Parallel(n_jobs=cfg["parallel"]["n_jobs"], verbose=0)(
                delayed(_fit_eval)(m, hp, k, tr.X, tr.y, fi, vi, cfg) for (m, hp, k, fi, vi) in jobs)
            cv = pd.DataFrame(nc_rows + list(res)).sort_values(["model", "hp", "fold"]).reset_index(drop=True)
        cv.to_csv(out_dir / "baselines_cv.csv", index=False)
        bsel = select_baselines(cv)
        bsel.drop(columns=["simplicity"]).to_csv(out_dir / "baseline_selection.csv", index=False)
        print(bsel[["model", "hp", "mean_acc", "std_acc", "mean_f1", "all_converged"]].to_string(index=False))
        print(f"(baselines {t_b['seconds']:.0f} s)")

        main_sel = bsel[bsel["model"].isin(MAIN_BASELINES)]
        best_baseline = str(main_sel.sort_values(["mean_acc", "mean_f1"], ascending=False).iloc[0]["model"])
        summary = {
            "folds": folds,
            "D_star": d_star,
            "D_flagship": cfg["hdc"]["D_flagship"],
            "dstar_rule": f"smallest D with mean validation accuracy within {cfg['validation']['dstar_tolerance_pp']} "
                          "pp of the best (each D at its own best epoch count)",
            "hdc_epochs": {int(r.D): int(r.best_epochs) for r in hdc_sel.itertuples()},
            "hdc_val": {int(r.D): {"mean_acc": float(r.mean_acc), "std_acc": float(r.std_acc),
                                   "mean_f1": float(r.mean_f1)} for r in hdc_sel.itertuples()},
            "baselines": {str(r.model): {"hp": json.loads(r.hp), "mean_acc": float(r.mean_acc),
                                         "std_acc": float(r.std_acc), "mean_f1": float(r.mean_f1),
                                         "all_converged": bool(r.all_converged)} for r in bsel.itertuples()},
            "best_baseline": best_baseline,
            "best_baseline_rule": "highest mean validation accuracy among NC, LDA, LR, linear SVM, MLP",
        }
        if not args.quick:
            save_json(summary, out_dir / "selection_summary.json")
        print(f"Best baseline (validation): {best_baseline}")
    if not args.quick:
        record_runtime("01_tune", t_all["seconds"])
    print(f"Done in {t_all['seconds']:.0f} s")


if __name__ == "__main__":
    main()
