"""Final stage, step 3: extra experiments E1-E9 (PROJECT_PROMPT.md §10).

E1 bit-position sensitivity    flip only bit b in a random 1% of stored values, every b (float32 and int8 baselines)
E2 MSB-targeted flips          flip the top exponent bit (30) or sign bit (31) of k float32 values, bit 7 of k int8
                               values, or k random HDC prototype bits
E3 theory vs experiment        predicted S1 accuracy of binary HDC from clean distances (Gaussian and exact binomial)
E4 angle preservation          normalized Hamming distance vs theta/pi for random training pairs (training data only)
E5 input corruption            clean models, corrupted test inputs (Gaussian noise, feature dropout, input MSB flips)
E6 efficiency                  stored bits, times, operations, accuracy vs memory (joins earlier results)
E7 statistical tests           McNemar tests and paired bootstrap CIs on clean test predictions
E8 confusion matrices          clean HDC(D*), clean best baseline, HDC(D*) at p = 0.1; per-class recall vs p
E9 seed variability            5 projection seeds for HDC(D*), 5 training seeds for the MLP (fresh fault seeds)
E10 LDA int8 diagnostics       why per-tensor int8 breaks LDA (training windows only)
E11 nearest mean and lifting   the nearest-class-mean rule raw, lifted (real or binarized means), and at D -> infinity

Usage: python scripts/04_extras.py --final | --validation [--only e1,e2,...] [--trials N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hdfault import baselines, hdc, stats  # noqa: E402
from hdfault.evaluate import macro_f1, model_scores, predict_with_rule, run_trials  # noqa: E402
from hdfault.faults import inject_bit_in_values, inject_random  # noqa: E402
from hdfault.quantize import store_model  # noqa: E402
from hdfault.stage import (FINAL_RETRAIN_KEY, Stage, build_stored_models, encode, fit_hdc, get_stage,  # noqa: E402
                           hdc_mu, master_projection, selection)
from hdfault.utils import ensure_dir, load_config, record_runtime, save_json, timer, trial_seed  # noqa: E402

EXP = {"e1": 11, "e2": 12, "e5": 15, "e9": 19, "s1": 1}
BASE_FAMILIES = ["nc", "lda", "lr", "svm", "mlp"]
KIND_ID = {"gaussian": 1, "dropout": 2, "input_msb": 3, "input_float_msb": 4}   # fixed ids keep E5 seeds reproducible


def focus_keys(sel: dict, cfg: dict) -> list[int]:
    """D* and the flagship D (deduplicated, ascending)."""
    return sorted({int(sel["D_star"]), int(cfg["hdc"]["D_flagship"])})


def test_hypervectors(stage: Stage, cfg: dict, master: np.ndarray, D: int) -> np.ndarray:
    """Clean test hypervectors (float32 +-1) of the final encoder at dimension D."""
    return encode(stage.X_test, hdc_mu(stage.out_dir, D), master[:D], cfg).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
def e1_bit_position(stage, models, sel, cfg, master, out, n_trials) -> None:
    """Accuracy when only bit b of a random 1% of stored values flips, for every bit position b."""
    frac = cfg["extras"]["e1"]["fraction"]
    rows = []
    for fam in BASE_FAMILIES:
        for fmt, nbits in (("float32", 32), ("int8", 8)):
            m = models[f"{fam}_{fmt}"]
            n_sel = max(1, int(round(frac * m.n_values())))
            corrupt = lambda mm, b, rng, n=n_sel: (inject_bit_in_values(mm, int(b), n, rng), n)  # noqa: E731
            rows += run_trials(m, stage.y_test, list(range(nbits)), n_trials, cfg["seeds"]["faults"], EXP["e1"],
                               corrupt=corrupt, X=stage.X_test, extra={"family": fam, "n_selected": n_sel})
        print(f"  E1 {fam} done")
    for D in focus_keys(sel, cfg):
        m = models[f"hdc_bin_D{D}"]
        n_sel = max(1, int(round(frac * m.n_values())))
        corrupt = lambda mm, b, rng, n=n_sel: (inject_bit_in_values(mm, 0, n, rng), n)  # noqa: E731
        rows += run_trials(m, stage.y_test, [0], n_trials, cfg["seeds"]["faults"], EXP["e1"], corrupt=corrupt,
                           H=test_hypervectors(stage, cfg, master, D), extra={"family": "hdc_bin", "n_selected": n_sel,
                                                                              "D": D})
    df = pd.DataFrame(rows).rename(columns={"value": "bit"})
    df.to_csv(out / "e1_bit_position_trials.csv", index=False)
    stats.curve_table(df.rename(columns={"bit": "value"}), "acc", cfg["stats"]["ci_level"],
                      group_cols=("model",)).rename(columns={"value": "bit"}).to_csv(out / "e1_bit_position.csv",
                                                                                     index=False)


def e2_msb(stage, models, sel, cfg, master, out, n_trials) -> None:
    """Accuracy after flipping the most significant bit of k random stored values."""
    ks = cfg["extras"]["e2"]["k"]
    rows = []
    variants = [("float32", 30, "exponent MSB (bit 30)"), ("float32", 31, "sign (bit 31)"), ("int8", 7, "MSB (bit 7)")]
    for fam in BASE_FAMILIES:
        for fmt, bit, label in variants:
            m = models[f"{fam}_{fmt}"]
            corrupt = lambda mm, k, rng, b=bit: (inject_bit_in_values(mm, b, int(k), rng), int(k))  # noqa: E731
            rows += run_trials(m, stage.y_test, ks, n_trials, cfg["seeds"]["faults"], EXP["e2"], corrupt=corrupt,
                               X=stage.X_test, extra={"family": fam, "bit": bit, "variant": f"{fmt} {label}"})
        print(f"  E2 {fam} done")
    for D in focus_keys(sel, cfg):
        m = models[f"hdc_bin_D{D}"]
        corrupt = lambda mm, k, rng: (inject_bit_in_values(mm, 0, int(k), rng), int(k))  # noqa: E731
        rows += run_trials(m, stage.y_test, ks, n_trials, cfg["seeds"]["faults"], EXP["e2"], corrupt=corrupt,
                           H=test_hypervectors(stage, cfg, master, D),
                           extra={"family": "hdc_bin", "bit": 0, "variant": "1-bit prototype", "D": D})
    df = pd.DataFrame(rows).rename(columns={"value": "k"})
    df.to_csv(out / "e2_msb_trials.csv", index=False)
    stats.curve_table(df.rename(columns={"k": "value"}), "acc", cfg["stats"]["ci_level"],
                      group_cols=("model", "variant")).rename(columns={"value": "k"}).to_csv(out / "e2_msb.csv",
                                                                                            index=False)


def e3_theory(stage, models, sel, cfg, master, out, fault_dir) -> None:
    """Predicted vs measured S1 accuracy of binary HDC.

    Faulty distance to prototype c: Ham' = Bin(D - d_c, p) + Bin(d_c, 1 - p), independent across prototypes, with mean
    d_c (1 - 2p) + D p and variance D p (1 - p). 'gauss' samples the normal approximation; 'binom' samples the exact
    binomials. Both treat each window's faults independently (same per-window marginal as the shared-fault experiment).
    """
    R = cfg["extras"]["e3"]["mc_samples"]
    p_grid = cfg["faults"]["p_grid"]
    curves = pd.read_csv(fault_dir / "s1_curves.csv")
    rows, margin_rows, window_margins = [], [], []
    y = stage.y_test
    for D in cfg["extras"]["e3"]["D"]:
        m = models[f"hdc_bin_D{D}"]
        H = test_hypervectors(stage, cfg, master, D)
        dots = model_scores(m, H=H)
        d = hdc.hamming_from_dot(dots, D)                                  # clean Hamming distances, n x 6
        n = d.shape[0]
        d_true = d[np.arange(n), y]
        d_other = np.where(np.arange(6)[None, :] == y[:, None], np.inf, d).min(axis=1)
        margin = (d_other - d_true) / D
        window_margins.append(pd.DataFrame({"D": D, "window": np.arange(n), "norm_margin": margin}))
        margin_rows.append({"D": D, "median_norm_margin": float(np.median(margin)),
                            "q10_norm_margin": float(np.quantile(margin, 0.1)),
                            "frac_negative": float(np.mean(margin < 0)), "frac_zero": float(np.mean(margin == 0))})
        rng = np.random.default_rng(trial_seed(cfg["seeds"]["extras"], 3, D))
        meas = curves[curves["model"] == f"hdc_bin_D{D}"].set_index("value")
        for p in p_grid:
            if p == 0:
                pred_g = pred_b = float(np.mean(np.argmin(d, axis=1) == y))
            else:
                mean = d * (1 - 2 * p) + D * p
                sd = np.sqrt(D * p * (1 - p))
                acc_g, acc_b = 0.0, 0.0
                for _ in range(R // 20):                                   # 20 draws at a time keeps memory small
                    z = mean[None] + sd * rng.standard_normal((20, n, 6))
                    acc_g += np.mean(np.argmin(z, axis=2) == y[None, :]) / (R // 20)
                    hb = rng.binomial((D - d).astype(np.int64)[None].repeat(20, 0), p) + \
                        rng.binomial(d.astype(np.int64)[None].repeat(20, 0), 1 - p)
                    acc_b += np.mean(np.argmin(hb, axis=2) == y[None, :]) / (R // 20)
                pred_g, pred_b = float(acc_g), float(acc_b)
            rows.append({"D": D, "p": p, "pred_gauss": pred_g, "pred_binom": pred_b,
                         "measured": float(meas.loc[p, "mean"]), "measured_lo": float(meas.loc[p, "ci_lo"]),
                         "measured_hi": float(meas.loc[p, "ci_hi"])})
        print(f"  E3 D={D} done")
    pd.DataFrame(rows).to_csv(out / "e3_theory.csv", index=False)
    pd.DataFrame(margin_rows).to_csv(out / "e3_margins.csv", index=False)
    # margins of the retrained vs the single-pass (E = 0) models: does retraining shrink the margins?
    rt_rows = []
    for D in focus_keys(sel, cfg):
        H = test_hypervectors(stage, cfg, master, D)
        for key in (f"hdc_bin_D{D}", f"hdc_bin_e0_D{D}"):
            d = hdc.hamming_from_dot(model_scores(models[key], H=H), D)
            n = d.shape[0]
            d_true = d[np.arange(n), y]
            d_other = np.where(np.arange(6)[None, :] == y[:, None], np.inf, d).min(axis=1)
            mg = (d_other - d_true) / D
            rt_rows.append({"model": key, "D": D, "epochs": models[key].meta["epochs"],
                            "median_margin_correct": float(np.median(mg[mg > 0])),
                            "median_margin_all": float(np.median(mg)), "frac_margin_below_0_01": float(np.mean(mg < 0.01)),
                            "frac_negative": float(np.mean(mg < 0))})
    pd.DataFrame(rt_rows).to_csv(out / "e3_margins_retraining.csv", index=False)
    pd.concat(window_margins).to_csv(out / "e3_window_margins.csv", index=False)


def e4_angles(stage, sel, cfg, master, out) -> None:
    """Normalized Hamming distance vs theta/pi for random training pairs (uses only training windows)."""
    tr_X = stage.X_train
    rng = np.random.default_rng(trial_seed(cfg["seeds"]["extras"], 4))
    n_pairs = cfg["extras"]["e4"]["n_pairs"]
    i = rng.integers(0, tr_X.shape[0], n_pairs)
    j = rng.integers(0, tr_X.shape[0], n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    mu = tr_X.mean(axis=0)
    A, B = tr_X[i] - mu, tr_X[j] - mu
    cos = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    theta = np.arccos(np.clip(cos, -1, 1)) / np.pi
    df = pd.DataFrame({"i": i, "j": j, "theta_over_pi": theta})
    summ = []
    for D in cfg["extras"]["e4"]["D"]:
        enc = hdc.HDCEncoder(master[:D])
        enc.mu = mu
        Hi, Hj = enc.encode(tr_X[i]), enc.encode(tr_X[j])
        ham = np.mean(Hi != Hj, axis=1)
        df[f"ham_D{D}"] = ham
        # Gaussian projection for reference (Charikar: P[sign differs] = theta / pi exactly)
        G = np.random.default_rng(trial_seed(cfg["seeds"]["extras"], 44, D)).standard_normal((D, tr_X.shape[1]))
        gham = np.mean(np.sign(A @ G.T) != np.sign(B @ G.T), axis=1)
        df[f"ham_gauss_D{D}"] = gham
        dev = ham - theta
        summ.append({"D": D, "mean_abs_dev": float(np.mean(np.abs(dev))), "rmse": float(np.sqrt(np.mean(dev ** 2))),
                     "mean_dev": float(np.mean(dev)), "corr": float(np.corrcoef(ham, theta)[0, 1]),
                     "expected_sd_mean": float(np.mean(np.sqrt(theta * (1 - theta) / D))),
                     "gauss_rmse": float(np.sqrt(np.mean((gham - theta) ** 2)))})
    df.to_csv(out / "e4_angles.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "e4_summary.csv", index=False)
    print("  E4 done")


def e5_input(stage, models, sel, cfg, master, out, n_trials) -> None:
    """Clean models on corrupted test inputs (all models see the same corrupted windows in a trial)."""
    e = cfg["extras"]["e5"]
    X, y = stage.X_test, stage.y_test
    focus = focus_keys(sel, cfg)
    eval_models = {k: models[f"{k}_float32"] for k in BASE_FAMILIES}
    eval_models.update({f"hdc_bin_D{D}": models[f"hdc_bin_D{D}"] for D in focus})
    mus = {D: hdc_mu(stage.out_dir, D) for D in focus}
    rows = []

    def corrupt(kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
        if kind == "gaussian":
            return X + rng.normal(0.0, level, X.shape) if level > 0 else X.copy()
        if kind == "dropout":
            Xc = X.copy()
            n_drop = int(round(level * X.shape[1]))
            for r in range(X.shape[0]):
                Xc[r, rng.choice(X.shape[1], n_drop, replace=False)] = 0.0
            return Xc
        if kind == "input_float_msb":
            # float32 inputs: flip bit 30 (top exponent bit) of k random features per window, as the instructor asked
            Xf = np.ascontiguousarray(X, dtype=np.float32)
            k = int(level)
            if k > 0:
                u = Xf.view(np.uint32)
                for r in range(X.shape[0]):
                    u[r, rng.choice(X.shape[1], k, replace=False)] ^= np.uint32(1 << 30)
            with np.errstate(invalid="ignore"):
                return Xf.astype(np.float64)
        # input MSB flips: int8 quantization with scale 1/127, flip bit 7 of k random features per window
        q = np.clip(np.round(X * 127), -127, 127).astype(np.int8)
        k = int(level)
        if k > 0:
            u = q.view(np.uint8)
            for r in range(X.shape[0]):
                u[r, rng.choice(X.shape[1], k, replace=False)] ^= np.uint8(0x80)
        return q.astype(np.float64) / 127.0

    levels = [("gaussian", [0.0] + list(e["sigma"])), ("dropout", [0.0] + list(e["dropout"])),
              ("input_msb", [0] + list(e["msb_k"])), ("input_float_msb", [0] + list(e["float_msb_k"]))]
    for kind, grid in levels:
        for li, level in enumerate(grid):
            for t in range(n_trials):
                seed = trial_seed(cfg["seeds"]["faults"], EXP["e5"], KIND_ID[kind], li, t)
                Xc = corrupt(kind, level, np.random.default_rng(seed))
                for key, m in eval_models.items():
                    if m.kind == "hdc_bin":
                        D = m.meta["D"]
                        scores = model_scores(m, H=encode(Xc, mus[D], master[:D], cfg).astype(np.float32))
                    else:
                        scores = model_scores(m, X=Xc)
                    strict, _, nonfin = predict_with_rule(scores)
                    rows.append({"corruption": kind, "level": float(level), "trial": t, "seed": seed, "model": key,
                                 "acc": float(np.mean(strict == y)), "frac_nonfinite": float(nonfin.mean())})
        print(f"  E5 {kind} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "e5_input_trials.csv", index=False)
    stats.curve_table(df.rename(columns={"level": "value"}), "acc", cfg["stats"]["ci_level"],
                      group_cols=("corruption", "model")).rename(columns={"value": "level"}).to_csv(
        out / "e5_input.csv", index=False)


def e6_efficiency(stage, out, fault_dir) -> None:
    """Join clean metrics, storage, timing, operation counts, and p@5 into one efficiency table."""
    clean = pd.read_csv(stage.out_dir / "clean_test.csv")
    summ = pd.read_csv(fault_dir / "s1_summary.csv")[["model", "p5_discrete", "p5_interp", "p5_status", "auc"]]
    df = clean.merge(summ, on="model", how="left")
    df.to_csv(out / "e6_efficiency.csv", index=False)
    print("  E6 done")


def e7_tests(stage, sel, cfg, out) -> None:
    """McNemar's test and paired bootstrap CIs for accuracy differences on clean test predictions."""
    preds = pd.read_csv(stage.out_dir / "clean_predictions.csv")
    y = preds["y_true"].to_numpy()
    vol = preds["volunteer"].to_numpy()
    best = sel["best_baseline"]
    ds, d10 = int(sel["D_star"]), int(cfg["hdc"]["D_flagship"])
    pairs = [(f"hdc_bin_D{ds}", f"{best}_float32", "HDC(D*) vs best baseline"),
             (f"hdc_bin_D{d10}", f"{best}_float32", "HDC(10,000) vs best baseline"),
             (f"hdc_bin_D{ds}", "nc_float32", "HDC(D*) vs nearest centroid (what lifting + retraining add)"),
             (f"hdc_bin_e0_D{ds}", "nc_float32", "HDC(D*, no retraining) vs nearest centroid (what lifting adds)"),
             (f"hdc_bin_D{ds}", f"hdc_bin_e0_D{ds}", "HDC(D*) with vs without retraining"),
             (f"{best}_float32", f"{best}_int8", "best baseline float32 vs int8 (quantization)"),
             (f"hdc_int8_D{ds}", f"hdc_bin_D{ds}", "HDC(D*) 8-bit vs 1-bit prototypes")]
    rows = []
    n_boot = cfg["stats"]["n_boot"]
    for a, b, label in pairs:
        if a not in preds or b not in preds or a == b:
            continue
        ca, cb = preds[a].to_numpy() == y, preds[b].to_numpy() == y
        mc = stats.mcnemar(ca, cb)
        diff = ca.astype(float) - cb.astype(float)
        lo, hi = stats.bootstrap_ci(diff, n_boot, np.random.default_rng(cfg["seeds"]["bootstrap"]))
        clo, chi = stats.cluster_bootstrap_ci(diff, vol, n_boot, np.random.default_rng(cfg["seeds"]["bootstrap"]))
        rows.append({"comparison": label, "model_a": a, "model_b": b, "acc_a": float(ca.mean()),
                     "acc_b": float(cb.mean()), "diff": float(diff.mean()), "diff_ci_lo": lo, "diff_ci_hi": hi,
                     "diff_cluster_ci_lo": clo, "diff_cluster_ci_hi": chi, **mc})
    df = pd.DataFrame(rows)
    m = len(df)
    order = np.argsort(df["p_exact"].to_numpy())
    holm = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * df["p_exact"].iloc[idx]))
        holm[idx] = running
    df["p_holm"] = holm
    df.to_csv(out / "e7_tests.csv", index=False)
    print("  E7 done")


def e8_confusion(stage, models, sel, cfg, master, out, n_trials) -> None:
    """Confusion matrices and per-class recall vs p (fault patterns rebuilt from the S1 seeds)."""
    preds = pd.read_csv(stage.out_dir / "clean_predictions.csv")
    y = stage.y_test
    ds, best = int(sel["D_star"]), sel["best_baseline"]
    cm = lambda pred: np.array([[int(np.sum((y == i) & (pred == j))) for j in range(6)] for i in range(6)])  # noqa
    result: dict[str, Any] = {"labels": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING",
                                         "LAYING"],
                              f"hdc_bin_D{ds}_clean": cm(preds[f"hdc_bin_D{ds}"].to_numpy()).tolist(),
                              f"{best}_float32_clean": cm(preds[f"{best}_float32"].to_numpy()).tolist()}
    p_grid = cfg["faults"]["p_grid"]
    recall_rows = []
    targets = [f"hdc_bin_D{ds}", f"{best}_float32", f"{best}_int8"]
    for key in targets:
        m = models[key]
        H = test_hypervectors(stage, cfg, master, m.meta["D"]) if m.kind.startswith("hdc") else None
        for i, p in enumerate(p_grid):
            total = np.zeros((6, 6), dtype=np.int64)
            for t in range(n_trials):
                rng = np.random.default_rng(trial_seed(cfg["seeds"]["faults"], EXP["s1"], i, t))
                faulty, _ = inject_random(m, p, rng, cfg["faults"]["sparse_max_p"])
                strict, _, _ = predict_with_rule(model_scores(faulty, X=stage.X_test, H=H))
                total += cm(strict)
            # recall = correct / windows of the class (windows counted wrong by the non-finite rule stay in the
            # denominator; they appear in no column of the confusion matrix)
            rec = np.diag(total) / (np.bincount(y, minlength=6) * n_trials)
            for c in range(6):
                recall_rows.append({"model": key, "p": p, "class": c, "recall": float(rec[c])})
            if key == f"hdc_bin_D{ds}" and np.isclose(p, 0.1):
                result[f"hdc_bin_D{ds}_p0.1_sum{n_trials}"] = total.tolist()
    save_json(result, out / "e8_confusion.json")
    pd.DataFrame(recall_rows).to_csv(out / "e8_class_recall.csv", index=False)
    print("  E8 done")


def e11_nearest_mean(stage, sel, cfg, master, out) -> None:
    """The nearest-class-mean rule with and without lifting, on the test set (the instructor's question).

    raw = nearest centroid on the features; lifted_real = nearest real-valued class mean of the hypervectors;
    lifted_sign = nearest binarized mean (single-pass HDC); kernel_limit = the D -> infinity limit (arc-cosine kernel).
    """
    X, y, Xt, yt = stage.X_train, stage.y_train, stage.X_test, stage.y_test
    mu = X.mean(axis=0)
    n_boot, seed = cfg["stats"]["n_boot"], cfg["seeds"]["bootstrap"]
    rows = []

    def add(variant, D, pred):
        correct = pred == yt
        lo, hi = stats.bootstrap_ci(correct, n_boot, np.random.default_rng(seed))
        rows.append({"variant": variant, "D": D, "acc": float(correct.mean()), "acc_ci_lo": lo, "acc_ci_hi": hi,
                     "macro_f1": macro_f1(pred, yt)})

    add("raw", 0, np.argmax(baselines.nc_scores(Xt, baselines.fit_nc(X, y)["centroids"]), axis=1))
    add("kernel_limit", -1, np.argmax(hdc.arccos_kernel_mean_scores(X, y, Xt, mu), axis=1))
    for D in cfg["hdc"]["D_grid"]:
        H, Ht = encode(X, mu, master[:D], cfg), encode(Xt, mu, master[:D], cfg)
        add("lifted_real", D, np.argmax(hdc.lifted_mean_scores(H, y, Ht), axis=1))
        add("lifted_sign", D, np.argmax(hdc.dot_scores(Ht, hdc.prototypes(hdc.class_sums(H, y))), axis=1))
    pd.DataFrame(rows).to_csv(out / "e11_nearest_mean.csv", index=False)
    print("  E11 done")


def e10_lda_quantization(stage, out) -> None:
    """Why int8 LDA fails, measured on the training windows only: score gaps, rounding steps, and which tensor hurts."""
    from hdfault.quantize import dequantize_int8, quantize_int8

    z = np.load(stage.out_dir / "models" / "lda.npz")
    W, b = z["W"], z["b"]
    X, y = stage.X_train, stage.y_train
    S = X @ W.T + b
    top2 = np.sort(S, axis=1)
    gap = top2[:, -1] - top2[:, -2]
    qW, sW = quantize_int8(W)
    qb, sb = quantize_int8(b)
    Wq, bq = dequantize_int8(qW, sW), dequantize_int8(qb, sb)
    acc = lambda Wx, bx: float(np.mean(np.argmax(X @ Wx.T + bx, axis=1) == y))  # noqa: E731
    err = X @ (Wq - W).T
    save_json({"note": "training windows only", "train_acc_float": acc(W, b), "train_acc_int8": acc(Wq, bq),
               "train_acc_int8_W_only": acc(Wq, b), "train_acc_int8_b_only": acc(W, bq),
               "step_W": sW, "step_b": sb, "max_abs_W": float(np.abs(W).max()),
               "median_top2_gap": float(np.median(gap)), "frac_gap_below_step_W": float(np.mean(gap < sW)),
               "score_error_sd_min": float(err.std(axis=0).min()), "score_error_sd_max": float(err.std(axis=0).max())},
              out / "e10_lda_quantization.json")
    print("  E10 done")


def e9_seeds(stage, sel, cfg, out, n_trials) -> None:
    """Spread of clean accuracy and p@5 over 5 projection seeds (HDC(D*)) and 5 MLP training seeds."""
    n_seeds = cfg["extras"]["e9"]["n_seeds"]
    ds = int(sel["D_star"])
    E = int(sel["hdc_epochs"][str(ds)])
    p_grid = cfg["faults"]["p_grid"]
    f = cfg["faults"]
    trial_rows = []
    for s in range(n_seeds):
        pseed = cfg["seeds"]["projection"] + s
        P = hdc.make_projection(max(cfg["hdc"]["D_grid"]), cfg["data"]["n_features"], pseed)[:ds]
        res = fit_hdc(stage.X_train, stage.y_train, P, E, cfg, trial_seed(cfg["seeds"]["hdc_retrain"], ds,
                                                                           FINAL_RETRAIN_KEY))
        m = store_model(f"hdc_bin_D{ds}_seed{pseed}", "hdc_bin", "binary", {"prototypes": hdc.prototypes(res["S"])},
                        {"D": ds})
        H = encode(stage.X_test, res["mu"], P, cfg).astype(np.float32)
        trial_rows += run_trials(m, stage.y_test, p_grid, n_trials, cfg["seeds"]["faults"], EXP["e9"], H=H,
                                 extra={"family": "hdc_bin", "seed_role": "projection", "seed_value": pseed})
    hp = sel["baselines"]["mlp"]["hp"]
    for s in range(n_seeds):
        est, _ = baselines.fit_estimator("mlp", hp, stage.X_train, stage.y_train, seed=s,
                                         max_iter=cfg["baselines"]["mlp"]["max_iter"])
        _, params = baselines.estimator_params("mlp", est)
        for fmt in ("float32", "int8"):
            m = store_model(f"mlp_{fmt}_seed{s}", "mlp", fmt, params)
            trial_rows += run_trials(m, stage.y_test, p_grid, n_trials, cfg["seeds"]["faults"], EXP["e9"],
                                     X=stage.X_test, extra={"family": f"mlp_{fmt}", "seed_role": "training",
                                                            "seed_value": s})
    df = pd.DataFrame(trial_rows)
    df.to_csv(out / "e9_seed_trials.csv", index=False)
    summ = stats.summarize_fault_trials(df, p_grid=p_grid, report_p=f["report_p"], n_boot=200,
                                        seed=cfg["seeds"]["bootstrap"], drop=f["p5_drop_pp"] / 100.0,
                                        p_lo=f["auc_range"][0], p_hi=f["auc_range"][1])
    meta = df.groupby("model")[["family", "seed_role", "seed_value"]].first().reset_index()
    summ.merge(meta, on="model").to_csv(out / "e9_seeds.csv", index=False)
    print("  E9 done")


# ----------------------------------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--note", default="", help="extra text for the test-access log entry")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--only", default="e1,e2,e3,e4,e5,e6,e7,e8,e9,e10,e11")
    parser.add_argument("--trials", type=int, default=None, help="override trial counts (debug only)")
    args = parser.parse_args()
    if args.trials is not None and args.final:
        raise SystemExit("The final run always uses the configured number of trials.")
    cfg = load_config()
    todo = [s.strip() for s in args.only.split(",") if s.strip()]
    with timer() as t_all:
        stage = get_stage(args.final, args.validation, script="scripts/04_extras.py",
                          purpose=f"final stage: extra experiments {','.join(todo)} on fixed final models" + (f"; {args.note}" if args.note else ""))
        sel = selection()
        models = build_stored_models(stage.out_dir, sel, cfg)
        master = master_projection(cfg)
        root = stage.out_dir.parent
        out = ensure_dir(root / ("extras" if stage.mode == "final" else "debug/extras"))
        fault_dir = root / ("faults" if stage.mode == "final" else "debug/faults")
        tr = lambda key: args.trials or cfg["extras"][key]["n_trials"]  # noqa: E731
        timings = {}
        for name in todo:
            t0 = time.perf_counter()
            if name == "e1":
                e1_bit_position(stage, models, sel, cfg, master, out, tr("e1"))
            elif name == "e2":
                e2_msb(stage, models, sel, cfg, master, out, tr("e2"))
            elif name == "e3":
                e3_theory(stage, models, sel, cfg, master, out, fault_dir)
            elif name == "e4":   # training windows only (all 7,352 in the final stage)
                e4_angles(stage, sel, cfg, master, out)
            elif name == "e5":
                e5_input(stage, models, sel, cfg, master, out, tr("e5"))
            elif name == "e6":
                e6_efficiency(stage, out, fault_dir)
            elif name == "e7":
                e7_tests(stage, sel, cfg, out)
            elif name == "e8":
                e8_confusion(stage, models, sel, cfg, master, out, args.trials or cfg["faults"]["n_trials"])
            elif name == "e9":
                e9_seeds(stage, sel, cfg, out, args.trials or cfg["faults"]["n_trials"])
            elif name == "e11":
                e11_nearest_mean(stage, sel, cfg, master, out)
            elif name == "e10":   # training windows only
                e10_lda_quantization(stage, out)
            else:
                raise SystemExit(f"unknown extra {name}")
            timings[name] = round(time.perf_counter() - t0, 1)
        save_json(timings, out / "timings.json")
    if stage.mode == "final" and args.only == parser.get_default("only"):   # only a full run sets the runtime
        record_runtime("04_extras", t_all["seconds"], note=f"parts: {timings}")
    print(f"Done in {t_all['seconds']:.0f} s  {timings}")


if __name__ == "__main__":
    main()
