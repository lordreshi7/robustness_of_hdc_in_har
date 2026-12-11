"""Final stage, step 2: the main fault-injection experiment (same fault model for every model).

S1 (main): each stored bit of the prototypes (HDC) or of the weights and biases (baselines) flips independently with
    probability p; the HDC projection matrix is fault-free (rebuilt on the fly in hardware).
S2 (HDC worst case): the same p also hits a stored 1-bit copy of the projection matrix; the test windows are
    re-encoded in every trial. The centering vector and the int8 scales stay protected.
p grid: 0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4; 30 trials per (model, p); trial seeds are stored.

Outputs (results/faults/): s1_trials.csv, s2_trials.csv, s1_curves.csv, s2_curves.csv, s1_summary.csv,
s2_summary.csv, s1_summary_lenient.csv
Usage: python scripts/03_fault_injection.py --final | --validation [--trials N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hdfault import stats  # noqa: E402
from hdfault.evaluate import model_scores, run_trials  # noqa: E402
from hdfault.faults import flip_bipolar, inject_random  # noqa: E402
from hdfault.stage import build_stored_models, encode, get_stage, hdc_mu, master_projection, selection  # noqa: E402
from hdfault.utils import ensure_dir, load_config, record_runtime, timer  # noqa: E402

EXP_S1, EXP_S2 = 1, 2


def summarize(df: pd.DataFrame, cfg: dict, out_dir: Path, tag: str) -> None:
    """Write the curve table and the summary metrics (strict rule; lenient rule for S1 as a check)."""
    f = cfg["faults"]
    kw = dict(p_grid=f["p_grid"], report_p=f["report_p"], n_boot=cfg["stats"]["n_boot"], seed=cfg["seeds"]["bootstrap"],
              drop=f["p5_drop_pp"] / 100.0, p_lo=f["auc_range"][0], p_hi=f["auc_range"][1],
              level=cfg["stats"]["ci_level"])
    stats.curve_table(df, "acc", cfg["stats"]["ci_level"]).to_csv(out_dir / f"{tag}_curves.csv", index=False)
    stats.summarize_fault_trials(df, acc_col="acc", **kw).to_csv(out_dir / f"{tag}_summary.csv", index=False)
    if tag == "s1":
        stats.curve_table(df, "acc_lenient", cfg["stats"]["ci_level"]).to_csv(out_dir / "s1_curves_lenient.csv",
                                                                               index=False)
        stats.summarize_fault_trials(df, acc_col="acc_lenient", **kw).to_csv(out_dir / "s1_summary_lenient.csv",
                                                                             index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--note", default="", help="extra text for the test-access log entry")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--trials", type=int, default=None, help="override the number of trials (debug only)")
    args = parser.parse_args()
    cfg = load_config()
    if args.trials is not None and args.final:
        raise SystemExit("The final run always uses the configured number of trials.")
    with timer() as t_all:
        stage = get_stage(args.final, args.validation, script="scripts/03_fault_injection.py",
                          purpose="final stage: fault injection S1 (all stored models) and S2 (HDC projection)" + (f"; {args.note}" if args.note else ""))
        sel = selection()
        models = build_stored_models(stage.out_dir, sel, cfg)
        master = master_projection(cfg)
        out_dir = ensure_dir(stage.out_dir.parent / ("faults" if stage.mode == "final" else "debug/faults"))
        p_grid = cfg["faults"]["p_grid"]
        n_trials = args.trials or cfg["faults"]["n_trials"]
        base = cfg["seeds"]["faults"]
        smp = cfg["faults"]["sparse_max_p"]
        y = stage.y_test

        # ---------------- S1 ----------------
        rows: list[dict] = []
        H_cache: dict[int, np.ndarray] = {}
        for key, m in models.items():
            t0 = time.perf_counter()
            extra = {"scenario": "S1", "family": m.meta["family"], "D": m.meta.get("D"),
                     "epochs": m.meta.get("epochs")}
            corrupt = lambda mm, p, rng: inject_random(mm, p, rng, smp)  # noqa: E731
            if m.kind.startswith("hdc"):
                D = m.meta["D"]
                if D not in H_cache:
                    H_cache = {D: encode(stage.X_test, hdc_mu(stage.out_dir, D), master[:D], cfg).astype(np.float32)}
                rows += run_trials(m, y, p_grid, n_trials, base, EXP_S1, corrupt=corrupt, H=H_cache[D], extra=extra)
            else:
                rows += run_trials(m, y, p_grid, n_trials, base, EXP_S1, corrupt=corrupt, X=stage.X_test, extra=extra)
            accs = pd.DataFrame(rows[-len(p_grid) * n_trials:]).groupby("value")["acc"].mean()
            print(f"  S1 {key:18s} {time.perf_counter() - t0:5.1f} s   " +
                  " ".join(f"{a:.3f}" for a in accs.to_numpy()))
        H_cache.clear()
        s1 = pd.DataFrame(rows)
        s1.to_csv(out_dir / "s1_trials.csv", index=False)
        summarize(s1, cfg, out_dir, "s1")

        # ---------------- S2 (binary HDC, retrained, every D) ----------------
        rows = []
        for key, m in models.items():
            if m.kind != "hdc_bin" or key.startswith("hdc_bin_e0"):
                continue
            t0 = time.perf_counter()
            D = m.meta["D"]
            P = master[:D]
            mu = hdc_mu(stage.out_dir, D)

            def corrupt(mm, p, rng, P=P):
                faulty, k1 = inject_random(mm, p, rng, smp)
                Pf, k2 = flip_bipolar(P, p, rng, smp)
                faulty.meta["P_faulty"] = Pf
                return faulty, k1 + k2

            def scorer(faulty, rng, mu=mu):
                H = encode(stage.X_test, mu, faulty.meta["P_faulty"], cfg)
                return model_scores(faulty, H=H)

            rows += run_trials(m, y, p_grid, n_trials, base, EXP_S2, corrupt=corrupt, scorer=scorer,
                               extra={"scenario": "S2", "family": "hdc_bin", "D": D, "epochs": m.meta["epochs"],
                                      "n_bits_s2": m.n_bits() + P.size})
            accs = pd.DataFrame(rows[-len(p_grid) * n_trials:]).groupby("value")["acc"].mean()
            print(f"  S2 {key:18s} {time.perf_counter() - t0:5.1f} s   " +
                  " ".join(f"{a:.3f}" for a in accs.to_numpy()))
        s2 = pd.DataFrame(rows)
        s2.to_csv(out_dir / "s2_trials.csv", index=False)
        summarize(s2, cfg, out_dir, "s2")
    if stage.mode == "final":
        record_runtime("03_fault_injection", t_all["seconds"])
    print(f"Done in {t_all['seconds']:.0f} s")


if __name__ == "__main__":
    main()
