"""Final stage, step 1: refit every selected configuration on all training windows and measure clean test metrics.

This is the first test-set access for modelling (logged in results/TEST_ACCESS_LOG.txt). All choices were fixed by
scripts/01_tune.py on validation folds; nothing here feeds back into a choice.

Outputs (results/final/): models/*.npz, clean_test.csv, clean_predictions.csv
Usage: python scripts/02_final_fit_and_clean_test.py --final        (official test set)
       python scripts/02_final_fit_and_clean_test.py --validation   (debug: fold 0 as pseudo-test, results/debug/)
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hdfault import stats  # noqa: E402
from hdfault.evaluate import macro_f1, model_scores, predict_with_rule  # noqa: E402
from hdfault.stage import (build_stored_models, encode, fit_final_models, get_stage, hdc_mu,  # noqa: E402
                           master_projection, selection)
from hdfault.utils import load_config, record_runtime, timer  # noqa: E402

N_FEATURES = 561


def median_time(fn: Callable[[], Any], runs: int) -> float:
    """Median wall-clock seconds of ``runs`` calls (after one warm-up call)."""
    fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def ops_per_inference(kind: str, meta: dict[str, Any], params: dict[str, np.ndarray]) -> dict[str, int]:
    """Operation counts per window: multiply-adds, additions, and bit operations (XOR/popcount)."""
    if kind == "hdc_bin":
        D = meta["D"]
        return {"ops_mac": 0, "ops_add": N_FEATURES * D, "ops_bit": 6 * D}
    if kind == "hdc_int8":
        D = meta["D"]
        return {"ops_mac": 6 * D, "ops_add": N_FEATURES * D, "ops_bit": 0}
    if kind == "centroid":
        return {"ops_mac": 6 * N_FEATURES, "ops_add": 6 * N_FEATURES, "ops_bit": 0}
    if kind == "linear":
        return {"ops_mac": 6 * N_FEATURES, "ops_add": 0, "ops_bit": 0}
    if kind == "mlp":
        H = params["W1"].shape[1]
        return {"ops_mac": N_FEATURES * H + 6 * H, "ops_add": 0, "ops_bit": 0}
    raise ValueError(kind)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true", help="use the official test set (logged)")
    parser.add_argument("--note", default="", help="extra text for the test-access log entry")
    parser.add_argument("--validation", action="store_true", help="debug run with fold 0 as a pseudo-test set")
    args = parser.parse_args()
    cfg = load_config()
    with timer() as t_all:
        stage = get_stage(args.final, args.validation, script="scripts/02_final_fit_and_clean_test.py",
                          purpose="final stage: refit selected models on all training windows; clean test metrics" + (f"; {args.note}" if args.note else ""))
        sel = selection()
        print(f"Stage: {stage.mode}; train {stage.X_train.shape}, test {stage.X_test.shape}; D* = {sel['D_star']}")
        info = fit_final_models(stage, sel, cfg)
        models = build_stored_models(stage.out_dir, sel, cfg)
        master = master_projection(cfg)
        y = stage.y_test
        n_boot, level = cfg["stats"]["n_boot"], cfg["stats"]["ci_level"]
        runs = cfg["extras"]["e6"]["timing_runs"]
        rows, preds = [], {"y_true": y, "volunteer": stage.subjects_test}
        H_cache: dict[int, np.ndarray] = {}
        for key, m in models.items():
            if m.kind.startswith("hdc"):
                D = m.meta["D"]
                mu = hdc_mu(stage.out_dir, D)
                if D not in H_cache:
                    H_cache = {D: encode(stage.X_test, mu, master[:D], cfg)}
                H = H_cache[D]
                scores = model_scores(m, H=H)
                infer = lambda m=m, mu=mu, D=D: np.argmax(model_scores(m, H=encode(stage.X_test, mu, master[:D], cfg)), 1)
                family = m.meta["family"]
                train_s = info["hdc"][str(D)]["train_s"] if m.meta["epochs"] > 0 or key.startswith("hdc_int8") \
                    else info["hdc"][str(D)]["train_single_pass_s"]
                extra_bits = N_FEATURES * D     # a stored 1-bit projection matrix (scenario S2 / storage)
                hp = f"D={D}, E={m.meta['epochs']}"
            else:
                scores = model_scores(m, X=stage.X_test)
                infer = lambda m=m: np.argmax(model_scores(m, X=stage.X_test), 1)
                family = m.meta["family"]
                train_s = info["baselines"][family]["train_s"]
                extra_bits = 0
                hp = ", ".join(f"{k}={v}" for k, v in m.meta["hp"].items()) or "-"
            strict, _, nonfinite = predict_with_rule(scores)
            correct = strict == y
            lo, hi = stats.bootstrap_ci(correct, n_boot, np.random.default_rng(cfg["seeds"]["bootstrap"]), level)
            clo, chi = stats.cluster_bootstrap_ci(correct, stage.subjects_test, n_boot,
                                                  np.random.default_rng(cfg["seeds"]["bootstrap"]), level)
            ops = ops_per_inference(m.kind, m.meta, m.dequantized() if m.kind == "mlp" else {})
            rows.append({"model": key, "family": family, "fmt": m.fmt, "kind": m.kind, "hp": hp,
                         "D": m.meta.get("D"), "epochs": m.meta.get("epochs"),
                         "acc": float(correct.mean()), "acc_ci_lo": lo, "acc_ci_hi": hi,
                         "acc_cluster_ci_lo": clo, "acc_cluster_ci_hi": chi, "macro_f1": macro_f1(strict, y),
                         "frac_nonfinite": float(nonfinite.mean()), "n_values": m.n_values(), "n_bits": m.n_bits(),
                         "n_bits_with_projection": m.n_bits() + extra_bits, "train_s": train_s,
                         "infer_s_per_window": median_time(infer, runs) / y.size, **ops})
            preds[key] = strict
            print(f"  {key:18s} acc {correct.mean():.4f} [{lo:.4f}, {hi:.4f}]  bits {m.n_bits():>9,}")
        # RBF-SVM: clean reference only
        with open(stage.out_dir / "models" / "rbf_svm.pkl", "rb") as fh:
            rbf = pickle.load(fh)
        pred = rbf.predict(stage.X_test)
        correct = pred == y
        lo, hi = stats.bootstrap_ci(correct, n_boot, np.random.default_rng(cfg["seeds"]["bootstrap"]), level)
        clo, chi = stats.cluster_bootstrap_ci(correct, stage.subjects_test, n_boot,
                                              np.random.default_rng(cfg["seeds"]["bootstrap"]), level)
        n_sv = rbf.support_vectors_.shape[0]
        n_vals = n_sv * N_FEATURES + rbf.dual_coef_.size + rbf.intercept_.size
        rows.append({"model": "rbf_svm", "family": "rbf_svm", "fmt": "float32", "kind": "kernel",
                     "hp": ", ".join(f"{k}={v}" for k, v in sel["baselines"]["rbf_svm"]["hp"].items()),
                     "D": None, "epochs": None, "acc": float(correct.mean()), "acc_ci_lo": lo, "acc_ci_hi": hi,
                     "acc_cluster_ci_lo": clo, "acc_cluster_ci_hi": chi, "macro_f1": macro_f1(pred, y),
                     "frac_nonfinite": 0.0, "n_values": int(n_vals), "n_bits": int(n_vals * 32),
                     "n_bits_with_projection": int(n_vals * 32), "train_s": info["baselines"]["rbf_svm"]["train_s"],
                     "infer_s_per_window": median_time(lambda: rbf.predict(stage.X_test), runs) / y.size,
                     "ops_mac": int(n_sv * (N_FEATURES + 1)), "ops_add": 0, "ops_bit": 0})
        preds["rbf_svm"] = pred
        print(f"  {'rbf_svm':18s} acc {correct.mean():.4f} [{lo:.4f}, {hi:.4f}]  ({n_sv} support vectors)")
        pd.DataFrame(rows).to_csv(stage.out_dir / "clean_test.csv", index=False)
        pd.DataFrame(preds).to_csv(stage.out_dir / "clean_predictions.csv", index=False)
    if stage.mode == "final":
        record_runtime("02_final_fit_and_clean_test", t_all["seconds"])
    print(f"Done in {t_all['seconds']:.0f} s")


if __name__ == "__main__":
    main()
