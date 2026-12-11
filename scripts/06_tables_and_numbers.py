"""Write every number the report uses (report/generated/numbers.tex) and every table (report/generated/tables/)
from saved results. Nothing here fits a model or reads the test set.

Macro names use letters only (LaTeX rule): D values are spelled (FiveK = 5,000), formats are Fp (float32) and Int
(int8). A JSON copy of all macros (report/generated/numbers.json) lets a script check the PDF text.
Usage: python scripts/06_tables_and_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hdfault.data import ACTIVITY_NAMES  # noqa: E402
from hdfault.utils import ROOT, ensure_dir, load_config, load_json, record_runtime, timer  # noqa: E402

R = ROOT / "results"
GEN = ensure_dir(ROOT / "report" / "generated")
TAB = ensure_dir(GEN / "tables")
DWORD = {256: "TwoFiftySix", 512: "FiveTwelve", 1000: "OneK", 2000: "TwoK", 5000: "FiveK", 10000: "TenK",
         20000: "TwentyK"}
FAM = {"nc": "Nc", "lda": "Lda", "lr": "Lr", "svm": "Svm", "mlp": "Mlp", "rbf_svm": "Rbf"}
FMT = {"float32": "Fp", "int8": "Int"}
NAME = {"nc": "Nearest centroid", "lda": "LDA", "lr": "Logistic regression", "svm": "Linear SVM", "mlp": "MLP",
        "rbf_svm": "RBF-SVM (reference)"}
SHORT = {"nc": "NC", "lda": "LDA", "lr": "LR", "svm": "SVM", "mlp": "MLP", "rbf_svm": "RBF-SVM (reference)"}
TEXTNAME = {"nc": "nearest centroid", "lda": "LDA", "lr": "logistic regression", "svm": "linear SVM", "mlp": "MLP"}
BASE = ["nc", "lda", "lr", "svm", "mlp"]
MACROS: dict[str, str] = {}


def mac(name: str, value: Any) -> None:
    """Register one macro (letters only)."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"bad macro name {name}")
    if name in MACROS and MACROS[name] != str(value):
        raise ValueError(f"macro {name} defined twice with different values")
    MACROS[name] = str(value)


def key_of(model: str) -> str:
    """Model id -> macro stem, e.g. hdc_bin_D5000 -> HdcFiveK, lr_int8 -> LrInt."""
    m = re.fullmatch(r"hdc_bin_D(\d+)", model)
    if m:
        return "Hdc" + DWORD[int(m.group(1))]
    m = re.fullmatch(r"hdc_bin_e0_D(\d+)", model)
    if m:
        return "HdcSingle" + DWORD[int(m.group(1))]
    m = re.fullmatch(r"hdc_int8_D(\d+)", model)
    if m:
        return "HdcEight" + DWORD[int(m.group(1))]
    if model == "rbf_svm":
        return "Rbf"
    fam, fmt = model.rsplit("_", 1)
    return FAM[fam] + FMT[fmt]


def label_of(model: str) -> str:
    """Human-readable model label for tables."""
    m = re.fullmatch(r"hdc_bin_D(\d+)", model)
    if m:
        return f"HDC 1-bit, $D={intc(int(m.group(1)))}$"
    m = re.fullmatch(r"hdc_bin_e0_D(\d+)", model)
    if m:
        return f"HDC 1-bit, $E=0$, $D={intc(int(m.group(1)))}$"
    m = re.fullmatch(r"hdc_int8_D(\d+)", model)
    if m:
        return f"HDC 8-bit, $D={intc(int(m.group(1)))}$"
    if model == "rbf_svm":
        return SHORT["rbf_svm"]
    fam, fmt = model.rsplit("_", 1)
    return f"{SHORT[fam]} ({fmt})"


def text_label(model: str) -> str:
    """Lower-case label for running text, e.g. 'int8 nearest centroid'."""
    fam, fmt = model.rsplit("_", 1)
    return f"{fmt} {TEXTNAME[fam]}"


def f1(x: float) -> str:
    """Percent with one decimal."""
    return f"{100 * x:.1f}"


def fp(p: float, status: str = "ok") -> str:
    """Format a flip probability for LaTeX."""
    if status == "below_grid":
        return "\\ensuremath{<10^{-5}}"
    if status == "above_grid":
        return "\\ensuremath{\\geq 0.4}"
    if p is None or not np.isfinite(p):
        return "--"
    if p == 0:
        return "\\ensuremath{<10^{-5}}"
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    if p >= 0.01:
        return f"{p:.3g}"
    if abs(m - 1) < 0.05:
        return f"\\ensuremath{{10^{{{e}}}}}"
    return f"\\ensuremath{{{m:.1f}\\times10^{{{e}}}}}"


def sg(x: float, nd: int = 1) -> str:
    """Signed number in math mode (true minus sign), e.g. $-4.8$; a value that rounds to zero prints as 0."""
    v = round(float(x), nd)
    return f"\\ensuremath{{{0:.{nd}f}}}" if v == 0 else f"\\ensuremath{{{v:+.{nd}f}}}"


def intc(n: float) -> str:
    """Integer with thousands separators for LaTeX."""
    return f"{int(round(n)):,}".replace(",", "{,}")


def write_table(name: str, body: str) -> None:
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------------
def dataset() -> None:
    ds = pd.read_csv(R / "dataset_summary.csv").set_index("split")
    cc = pd.read_csv(R / "class_counts.csv")
    mac("NTrain", intc(ds.loc["train", "n_windows"]))
    mac("NTest", intc(ds.loc["test", "n_windows"]))
    mac("NTrainVol", int(ds.loc["train", "n_volunteers"]))
    mac("NTestVol", int(ds.loc["test", "n_volunteers"]))
    mac("NFeat", int(ds.loc["train", "n_features"]))
    mac("NDupNames", int(ds.loc["train", "n_duplicate_feature_names"]))
    piv = cc.pivot(index="class_index", columns="split", values="count")
    share = piv["test"] / piv["test"].sum()  # accuracy of always predicting one class
    mac("TestShareMin", f1(share.min()))
    mac("TestShareMax", f1(share.max()))
    rows = []
    for c in range(6):
        tr, te = piv.loc[c, "train"], piv.loc[c, "test"]
        rows.append(f"{ACTIVITY_NAMES[c].replace('_', ' ').title()} & {intc(tr)} & {100 * tr / piv['train'].sum():.1f} "
                    f"& {intc(te)} & {100 * te / piv['test'].sum():.1f} \\\\")
    body = ("\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{Training (21 volunteers)} & "
            "\\multicolumn{2}{c}{Test (9 volunteers)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "Activity & Windows & \\% & Windows & \\% \\\\\n\\midrule\n" + "\n".join(rows) +
            f"\n\\midrule\nTotal & {intc(piv['train'].sum())} & 100.0 & {intc(piv['test'].sum())} & 100.0 \\\\\n"
            "\\bottomrule\n\\end{tabular}\n")
    write_table("T1_dataset", body)


def validation(cfg: dict) -> dict:
    sel = load_json(R / "tuning" / "selection_summary.json")
    hsel = pd.read_csv(R / "tuning" / "hdc_selection.csv")
    bsel = pd.read_csv(R / "tuning" / "baseline_selection.csv").set_index("model")
    cv = pd.read_csv(R / "tuning" / "baselines_cv.csv")
    sweep = pd.read_csv(R / "tuning" / "hdc_sweep.csv")
    ds = int(sel["D_star"])
    mac("Dstar", intc(ds))
    mac("DFlag", intc(sel["D_flagship"]))
    mac("EpochsDstar", sel["hdc_epochs"][str(ds)])
    mac("EpochsFlag", sel["hdc_epochs"][str(sel["D_flagship"])])
    mac("DstarTol", cfg["validation"]["dstar_tolerance_pp"])
    best_row = hsel.loc[hsel["mean_acc"].idxmax()]
    mac("ValBestHdcAcc", f1(best_row["mean_acc"]))
    mac("ValBestHdcD", intc(best_row["D"]))
    for r in hsel.itertuples():
        w = DWORD[int(r.D)]
        mac(f"ValAccHdc{w}", f1(r.mean_acc))
        mac(f"ValStdHdc{w}", f1(r.std_acc))
        mac(f"ValAccHdcSingle{w}", f1(r.mean_acc_no_retrain))
        mac(f"ValAccHdcEight{w}", f1(r.mean_acc_int8))
        mac(f"EpochsHdc{w}", int(r.best_epochs))
    for fam in BASE + ["rbf_svm"]:
        mac(f"ValAcc{FAM[fam]}", f1(bsel.loc[fam, "mean_acc"]))
        mac(f"ValStd{FAM[fam]}", f1(bsel.loc[fam, "std_acc"]))
    gains = 100 * (hsel["mean_acc"] - hsel["mean_acc_no_retrain"])
    mac("ValRetrainGainMin", f"{gains.min():.1f}")
    mac("ValRetrainGainMax", f"{gains.max():.1f}")
    lda_none = cv[(cv["model"] == "lda") & (cv["hp"] == '{"shrinkage": null}')]["val_acc"].mean()
    mac("ValAccLdaNoShrink", f1(lda_none))
    mac("BestBaseline", NAME[sel["best_baseline"]])
    hp = {m: sel["baselines"][m]["hp"] for m in sel["baselines"]}
    mac("HpLrC", f"{hp['lr']['C']:g}")
    mac("HpSvmC", f"{hp['svm']['C']:g}")
    mac("HpMlpH", hp["mlp"]["H"])
    mac("HpMlpAlpha", f"{hp['mlp']['alpha']:g}")
    mac("HpLdaShrink", str(hp["lda"]["shrinkage"]))
    mac("HpRbfC", f"{hp['rbf_svm']['C']:g}")
    mac("HpRbfGamma", f"{hp['rbf_svm']['gamma']:g}")

    # T2: grids, chosen values, validation scores
    b = cfg["baselines"]
    grid_txt = {
        "nc": "--",
        "lda": "shrinkage $\\in$ \\{none, auto, 0.1, 0.3, 0.5\\}",
        "lr": "$C\\in\\{10^{-3},\\dots,10^{2}\\}$ (6 values)",
        "svm": "$C\\in\\{10^{-3},\\dots,10\\}$ (5 values)",
        "mlp": "$H\\in\\{64,128,256\\}$, $\\alpha\\in\\{10^{-4},10^{-3},10^{-2}\\}$",
        "rbf_svm": "$C\\in\\{1,10,100\\}$, $\\gamma\\in\\{10^{-3},10^{-2},10^{-1}\\}$",
    }
    chosen = {"nc": "--", "lda": f"shrinkage = {hp['lda']['shrinkage']}", "lr": f"$C={hp['lr']['C']:g}$",
              "svm": f"$C={hp['svm']['C']:g}$", "mlp": f"$H={hp['mlp']['H']}$, $\\alpha={hp['mlp']['alpha']:g}$",
              "rbf_svm": f"$C={hp['rbf_svm']['C']:g}$, $\\gamma={hp['rbf_svm']['gamma']:g}$"}
    rows = [f"HDC 1-bit & $D\\in\\{{256,\\dots,20{{,}}000\\}}$ (7 values), $E\\in\\{{0,1,2,3,5,10,20\\}}$ & "
            f"$\\DS={intc(ds)}$, $E={sel['hdc_epochs'][str(ds)]}$ & "
            f"{f1(sel['hdc_val'][str(ds)]['mean_acc'])} $\\pm$ {f1(sel['hdc_val'][str(ds)]['std_acc'])} & "
            f"{f1(sel['hdc_val'][str(ds)]['mean_f1'])} \\\\",
            f" & & $D={intc(sel['D_flagship'])}$, $E={sel['hdc_epochs'][str(sel['D_flagship'])]}$ & "
            f"{f1(sel['hdc_val'][str(sel['D_flagship'])]['mean_acc'])} $\\pm$ "
            f"{f1(sel['hdc_val'][str(sel['D_flagship'])]['std_acc'])} & "
            f"{f1(sel['hdc_val'][str(sel['D_flagship'])]['mean_f1'])} \\\\"]
    for fam in BASE + ["rbf_svm"]:
        r = bsel.loc[fam]
        rows.append(f"{SHORT[fam]} & {grid_txt[fam]} & {chosen[fam]} & {f1(r['mean_acc'])} $\\pm$ {f1(r['std_acc'])} "
                    f"& {f1(r['mean_f1'])} \\\\")
    body = ("\\begin{tabular}{lp{4.4cm}p{3.0cm}rr}\n\\toprule\nModel & Grid & Chosen & Val.\\ acc.\\ (\\%) & Val.\\ F1 (\\%) \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("T2_hyperparameters", body)

    # Appendix A: HDC grid D x E and baseline grids
    piv = sweep.groupby(["D", "epochs"])["val_acc"].mean().unstack("epochs")
    Es = list(piv.columns)
    rows = []
    for D in piv.index:
        best_e = int(hsel.set_index("D").loc[D, "best_epochs"])
        cells = []
        for E in Es:
            v = f1(piv.loc[D, E])
            cells.append(f"\\textbf{{{v}}}" if E == best_e else v)
        rows.append(f"{intc(D)} & " + " & ".join(cells) + f" & {f1(hsel.set_index('D').loc[D, 'mean_acc_int8'])} \\\\")
    body = ("\\begin{tabular}{r" + "r" * len(Es) + "r}\n\\toprule\n & \\multicolumn{" + str(len(Es)) +
            "}{c}{HDC 1-bit, retraining epochs $E$} & 8-bit \\\\\n\\cmidrule(lr){2-" + str(len(Es) + 1) + "}\n"
            "$D$ & " + " & ".join(str(e) for e in Es) + " & at $E^\\star$ \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA1_hdc_validation", body)
    agg = cv.groupby(["model", "hp"]).agg(acc=("val_acc", "mean"), sd=("val_acc", "std"), f1=("val_f1", "mean"),
                                          fit=("fit_s", "mean")).reset_index()
    rows = []
    for fam in ["lda", "lr", "svm", "mlp", "rbf_svm"]:
        g = agg[agg["model"] == fam]
        for r in g.itertuples():
            hpd = json.loads(r.hp)
            hp_txt = ", ".join(f"{k} = {v if v is not None else 'none'}" for k, v in hpd.items())
            mark = "$\\star$" if json.loads(bsel.loc[fam, "hp"]) == hpd else ""
            hp_tex = hp_txt.replace("alpha", "$\\alpha$").replace("gamma", "$\\gamma$")
            rows.append(f"{NAME[fam]} & {hp_tex} {mark} & "
                        f"{f1(r.acc)} $\\pm$ {f1(r.sd)} & {f1(r.f1)} & {r.fit:.1f} \\\\")
    body = ("\\begin{tabular}{llrrr}\n\\toprule\nModel & Hyperparameters & Val.\\ acc.\\ (\\%) & Val.\\ F1 (\\%) & "
            "Fit (s) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA2_baseline_validation", body)
    return sel


def clean(sel: dict) -> pd.DataFrame:
    ct = pd.read_csv(R / "final" / "clean_test.csv")
    for r in ct.itertuples():
        k = key_of(r.model)
        mac(f"Acc{k}", f1(r.acc))
        mac(f"AccLo{k}", f1(r.acc_ci_lo))
        mac(f"AccHi{k}", f1(r.acc_ci_hi))
        mac(f"AccClLo{k}", f1(r.acc_cluster_ci_lo))
        mac(f"AccClHi{k}", f1(r.acc_cluster_ci_hi))
        mac(f"FOne{k}", f1(r.macro_f1))
        mac(f"Bits{k}", intc(r.n_bits))
        mac(f"Params{k}", intc(r.n_values))
        mac(f"TrainS{k}", f"{r.train_s:.2f}")
        mac(f"InferUs{k}", f"{1e6 * r.infer_s_per_window:.1f}")
    c = ct.set_index("model")
    for fam in BASE:
        d = 100 * (c.loc[f"{fam}_int8", "acc"] - c.loc[f"{fam}_float32", "acc"])
        mac(f"QuantDelta{FAM[fam]}", sg(d))
    others = [abs(100 * (c.loc[f"{f}_int8", "acc"] - c.loc[f"{f}_float32", "acc"])) for f in BASE if f != "lda"]
    mac("QuantDeltaMaxOther", f"{max(others):.1f}")
    best = sel["best_baseline"]
    mac("AccBestBaseline", f1(c.loc[f"{best}_float32", "acc"]))
    ds = int(sel["D_star"])
    gap = 100 * (c.loc[f"{best}_float32", "acc"] - c.loc[f"hdc_bin_D{ds}", "acc"])
    mac("GapHdcDstarBest", f"{gap:.1f}")
    gap10 = 100 * (c.loc[f"{best}_float32", "acc"] - c.loc[f"hdc_bin_D{sel['D_flagship']}", "acc"])
    mac("GapHdcFlagBest", f"{gap10:.1f}")
    strong = [c.loc[f"{f}_float32", "acc"] for f in ["lda", "lr", "svm", "mlp"]]
    hdcs = [c.loc[f"hdc_bin_D{ds}", "acc"], c.loc[f"hdc_bin_D{sel['D_flagship']}", "acc"]]
    gaps = [100 * (b_ - h_) for b_ in strong for h_ in hdcs]
    mac("GapHdcAllMin", f"{min(gaps):.1f}")
    mac("GapHdcAllMax", f"{max(gaps):.1f}")
    leads = [100 * (h_ - c.loc["nc_int8", "acc"]) for h_ in hdcs]
    mac("LeadHdcNcIntMin", f"{min(leads):.1f}")
    mac("LeadHdcNcIntMax", f"{max(leads):.1f}")
    lift = 100 * (c.loc[f"hdc_bin_e0_D{ds}", "acc"] - c.loc["nc_float32", "acc"])
    mac("LiftGainDstar", f"{lift:.1f}")
    lift10 = 100 * (c.loc[f"hdc_bin_e0_D{sel['D_flagship']}", "acc"] - c.loc["nc_float32", "acc"])
    mac("LiftGainFlag", f"{lift10:.1f}")
    rt = 100 * (c.loc[f"hdc_bin_D{ds}", "acc"] - c.loc[f"hdc_bin_e0_D{ds}", "acc"])
    mac("RetrainGainDstar", f"{rt:.1f}")
    hdc_best = c[c.index.str.match(r"^hdc_bin_D\d+$")]["acc"]
    mac("AccHdcMax", f1(hdc_best.max()))
    base_accs = c.loc[[f"{f}_float32" for f in ["lda", "lr", "svm", "mlp"]], "acc"]
    mac("AccBaseMin", f1(base_accs.min()))
    mac("AccBaseMax", f1(base_accs.max()))
    # dynamic range of the stored weights: max|w| / median|w| (sets how far one high-order bit flip moves a value)
    for fam, tensor in (("nc", "centroids"), ("lda", "W"), ("lr", "W"), ("svm", "W"), ("mlp", "W1")):
        w = np.abs(np.load(R / "final" / "models" / f"{fam}.npz")[tensor]).ravel()
        mac(f"Range{FAM[fam]}", f"{w.max() / np.median(w):.0f}" if w.max() / np.median(w) >= 10
            else f"{w.max() / np.median(w):.1f}")
    lda = np.load(R / "final" / "models" / "lda.npz")
    mac("LdaMaxW", intc(np.abs(lda["W"]).max()))
    mac("LdaMinB", intc(np.abs(lda["b"]).min()))
    mac("LdaMaxB", intc(np.abs(lda["b"]).max()))
    # T3
    order = [f"hdc_bin_D{ds}", f"hdc_bin_D{sel['D_flagship']}", f"hdc_bin_e0_D{ds}", f"hdc_int8_D{ds}"] + \
            [f"{f}_{fmt}" for f in BASE for fmt in ("float32", "int8")] + ["rbf_svm"]
    rows = []
    for mdl in order:
        r = c.loc[mdl]
        bits = intc(r["n_bits"])
        if mdl.startswith("hdc_bin"):
            bits += f" ({intc(r['n_bits_with_projection'])})"
        rows.append(f"{label_of(mdl)} & {f1(r['acc'])} [{f1(r['acc_ci_lo'])}, {f1(r['acc_ci_hi'])}] & "
                    f"{f1(r['macro_f1'])} & {bits} & {r['train_s']:.2f} & {1e6 * r['infer_s_per_window']:.1f} \\\\")
        if mdl in (f"hdc_int8_D{ds}", "mlp_int8"):
            rows.append("\\midrule")
    body = ("\\begin{tabular}{lrrrrr}\n\\toprule\nModel & Accuracy (\\%) [95\\% CI] & Macro-F1 (\\%) & "
            "Stored bits & Train (s) & Infer.\\ ($\\mu$s/win.) \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write_table("T3_clean", body)
    # Appendix: full HDC D sweep, clean
    rows = []
    for D in sorted(int(x.split("D")[1]) for x in c.index if re.fullmatch(r"hdc_bin_D\d+", x)):
        r = c.loc[f"hdc_bin_D{D}"]
        rows.append(f"{intc(D)} & {int(sel['hdc_epochs'][str(D)])} & {f1(r['acc'])} [{f1(r['acc_ci_lo'])}, "
                    f"{f1(r['acc_ci_hi'])}] & [{f1(r['acc_cluster_ci_lo'])}, {f1(r['acc_cluster_ci_hi'])}] & "
                    f"{f1(r['macro_f1'])} & {intc(r['n_bits'])} \\\\")
    body = ("\\begin{tabular}{rrrrrr}\n\\toprule\n$D$ & $E$ & Accuracy (\\%) [window CI] & [volunteer CI] & "
            "Macro-F1 (\\%) & Stored bits \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA3_hdc_clean_sweep", body)
    return ct


def robustness(sel: dict, cfg: dict) -> None:
    s1 = pd.read_csv(R / "faults" / "s1_summary.csv").set_index("model")
    s2 = pd.read_csv(R / "faults" / "s2_summary.csv").set_index("model")
    s1l = pd.read_csv(R / "faults" / "s1_summary_lenient.csv").set_index("model")
    ds, d10 = int(sel["D_star"]), int(sel["D_flagship"])
    rp = cfg["faults"]["report_p"]
    tags = {rp[0]: "Pa", rp[1]: "Pb", rp[2]: "Pc"}
    for tag_s, summ in (("", s1), ("SII", s2)):
        for mdl, r in summ.iterrows():
            k = key_of(mdl) + tag_s
            mac(f"PFive{k}", fp(r["p5_discrete"], "below_grid" if r["p5_status"] == "below_grid" else "ok"))
            mac(f"PFiveI{k}", fp(r["p5_interp"], r["p5_status"]))
            mac(f"PFiveLo{k}", fp(r["p5_lo"]))
            mac(f"PFiveHi{k}", fp(r["p5_hi"]))
            mac(f"Auc{k}", f"{r['auc']:.3f}")
            mac(f"AucLo{k}", f"{r['auc_lo']:.3f}")
            mac(f"AucHi{k}", f"{r['auc_hi']:.3f}")
            for p, t in tags.items():
                mac(f"Acc{t}{k}", f1(r[f"acc_at_{p:g}"]))
                mac(f"Acc{t}Lo{k}", f1(r[f"acc_at_{p:g}_lo"]))
                mac(f"Acc{t}Hi{k}", f1(r[f"acc_at_{p:g}_hi"]))
    for mdl, r in s1l.iterrows():
        k = key_of(mdl) + "Len"
        mac(f"Auc{k}", f"{r['auc']:.3f}")
        mac(f"PFiveI{k}", fp(r["p5_interp"], r["p5_status"]))
    # headline ratios: HDC p@5 vs the most robust int8 and float32 baseline
    hd = s1.loc[f"hdc_bin_D{d10}", "p5_interp"]
    best_int8 = max(BASE, key=lambda f: s1.loc[f"{f}_int8", "p5_interp"] if np.isfinite(s1.loc[f"{f}_int8", "p5_interp"]) else 0)
    mac("MostRobustIntBaseline", NAME[best_int8])
    mac("RatioPFiveFlagVsBestInt", f"{hd / s1.loc[f'{best_int8}_int8', 'p5_interp']:.0f}")
    mac("RatioPFiveDstarVsBestInt", f"{s1.loc[f'hdc_bin_D{ds}', 'p5_interp'] / s1.loc[f'{best_int8}_int8', 'p5_interp']:.0f}")
    best_int8_auc = max(BASE, key=lambda f: s1.loc[f"{f}_int8", "auc"])
    mac("MostRobustIntBaselineAuc", NAME[best_int8_auc])
    # crossover: smallest tested p from which binary HDC beats every baseline variant at that p and all larger p
    curves = pd.read_csv(R / "faults" / "s1_curves.csv")
    piv = curves.pivot(index="value", columns="model", values="mean").sort_index()
    base_cols = [f"{f}_{fmt}" for f in BASE for fmt in ("float32", "int8")]
    best_base = piv[base_cols].max(axis=1)
    for D in (ds, d10):
        wins = (piv[f"hdc_bin_D{D}"] > best_base).to_numpy()
        grid = piv.index.to_numpy()
        cross = None
        for i in range(len(grid)):
            if wins[i:].all():
                cross = grid[i]
                break
        mac(f"CrossP{DWORD[D]}", fp(cross) if cross is not None else "--")
        i3 = int(np.flatnonzero(np.isclose(grid, 1e-3))[0])
        mac(f"BestBaseAtPa", f1(best_base.iloc[i3]))
        mac(f"BestBaseAtPaName", text_label(piv[base_cols].iloc[i3].idxmax()))
        i1 = int(np.flatnonzero(np.isclose(grid, 0.1))[0])
        mac(f"BestBaseAtPc", f1(best_base.iloc[i1]))
        mac(f"BestBaseAtPcName", text_label(piv[base_cols].iloc[i1].idxmax()))
        single_better = (piv[f"hdc_bin_e0_D{D}"] >= piv[f"hdc_bin_D{D}"]).to_numpy()
        cross_rt = next((grid[i] for i in range(1, len(grid)) if single_better[i:].all()), None)
        mac(f"RetrainCrossP{DWORD[D]}", fp(cross_rt) if cross_rt is not None else "--")
    # T4: robustness summary (S1)
    order = [f"hdc_bin_D{D}" for D in cfg["hdc"]["D_grid"]] + [f"hdc_bin_e0_D{ds}", f"hdc_bin_e0_D{d10}",
                                                               f"hdc_int8_D{ds}", f"hdc_int8_D{d10}"] + \
            [f"{f}_{fmt}" for fmt in ("int8", "float32") for f in BASE]
    rows = []
    for mdl in order:
        r = s1.loc[mdl]
        cells = [label_of(mdl), f1(r["clean_acc"]),
                 fp(r["p5_discrete"], "below_grid" if r["p5_status"] == "below_grid" else "ok"),
                 (fp(r["p5_interp"], r["p5_status"]) +
                  (f" [{fp(r['p5_lo'])}, {fp(r['p5_hi'])}]" if r["p5_status"] == "ok" else "")),
                 f"{r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}]"]
        for p in rp:
            cells.append(f"{f1(r[f'acc_at_{p:g}'])}")
        rows.append(" & ".join(cells) + " \\\\")
        if mdl in (f"hdc_bin_D{cfg['hdc']['D_grid'][-1]}", f"hdc_int8_D{d10}", "mlp_int8"):
            rows.append("\\midrule")
    body = ("\\begin{tabular}{lrrlrrrr}\n\\toprule\n & Clean & \\multicolumn{2}{c}{p@5} & AUC & "
            "\\multicolumn{3}{c}{Mean accuracy (\\%) at $p=$} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){6-8}\n"
            "Model (S1) & (\\%) & tested & interpolated [95\\% CI] & [95\\% CI] & $10^{-3}$ & $10^{-2}$ & 0.1 \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("T4_robustness", body)
    # Appendix: S2 table and strict vs lenient
    rows = []
    for D in cfg["hdc"]["D_grid"]:
        a, b_ = s1.loc[f"hdc_bin_D{D}"], s2.loc[f"hdc_bin_D{D}"]
        rows.append(f"{intc(D)} & {fp(a['p5_interp'], a['p5_status'])} & {fp(b_['p5_interp'], b_['p5_status'])} & "
                    f"{a['auc']:.3f} & {b_['auc']:.3f} & {f1(a['acc_at_0.1'])} & {f1(b_['acc_at_0.1'])} \\\\")
    body = ("\\begin{tabular}{rrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{p@5 (interpolated)} & "
            "\\multicolumn{2}{c}{AUC} & \\multicolumn{2}{c}{Acc.\\ at $p=0.1$ (\\%)} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n$D$ & S1 & S2 & S1 & S2 & S1 & S2 \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA4_s1_vs_s2", body)
    rows = []
    for f in BASE:
        for fmt in ("float32", "int8"):
            mdl = f"{f}_{fmt}"
            a, b_ = s1.loc[mdl], s1l.loc[mdl]
            rows.append(f"{label_of(mdl)} & {fp(a['p5_interp'], a['p5_status'])} & "
                        f"{fp(b_['p5_interp'], b_['p5_status'])} & {a['auc']:.3f} & {b_['auc']:.3f} \\\\")
    body = ("\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{p@5 (interpolated)} & "
            "\\multicolumn{2}{c}{AUC} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nModel & strict & lenient & "
            "strict & lenient \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA5_nonfinite_rule", body)
    # T5: controls
    def ctl(a: str, b: str) -> str:
        ra, rb = s1.loc[a], s1.loc[b]
        return (f"{label_of(a)} & {fp(ra['p5_interp'], ra['p5_status'])} & {ra['auc']:.3f} & "
                f"{label_of(b)} & {fp(rb['p5_interp'], rb['p5_status'])} & {rb['auc']:.3f} \\\\")
    rows = [
        "\\multicolumn{7}{l}{\\emph{High dimension} (binary HDC, S1)} \\\\",
        "& " + ctl("hdc_bin_D256", f"hdc_bin_D{d10}"),
        "\\multicolumn{7}{l}{\\emph{Single-bit storage} (same sums, same $D$)} \\\\",
        "& " + ctl(f"hdc_bin_D{ds}", f"hdc_int8_D{ds}"),
        "& " + ctl(f"hdc_bin_D{d10}", f"hdc_int8_D{d10}"),
        "\\multicolumn{7}{l}{\\emph{Averaged class prototype} (int8)} \\\\",
        "& " + ctl("nc_int8", "lr_int8"),
        "& " + ctl("nc_int8", "svm_int8"),
        "& " + ctl("nc_int8", "lda_int8"),
        "\\multicolumn{7}{l}{\\emph{Lifting} (nearest mean with vs without lifting; int8 NC)} \\\\",
        "& " + ctl(f"hdc_bin_e0_D{ds}", "nc_int8"),
        "\\multicolumn{7}{l}{\\emph{Storage format} (float32 vs int8)} \\\\",
    ]
    for f in BASE:
        rows.append("& " + ctl(f"{f}_int8", f"{f}_float32"))
    body = ("\\begin{tabular}{llrrlrr}\n\\toprule\n & Model A & p@5 & AUC & Model B & p@5 & AUC \\\\\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("T5_controls", body)


def extras(sel: dict, cfg: dict) -> None:
    X = R / "extras"
    ds, d10, best = int(sel["D_star"]), int(sel["D_flagship"]), sel["best_baseline"]
    # E1
    e1 = pd.read_csv(X / "e1_bit_position.csv")
    for f in BASE:
        g = e1[e1["model"] == f"{f}_float32"].set_index("bit")
        mac(f"EOneBitThirty{FAM[f]}", f1(g.loc[30, "mean"]))
        mac(f"EOneBitThirtyOne{FAM[f]}", f1(g.loc[31, "mean"]))
        mac(f"EOneMantissaMin{FAM[f]}", f1(g.loc[0:22, "mean"].min()))
        gi = e1[e1["model"] == f"{f}_int8"].set_index("bit")
        mac(f"EOneBitSeven{FAM[f]}", f1(gi.loc[7, "mean"]))
        mac(f"EOneBitZeroInt{FAM[f]}", f1(gi.loc[0, "mean"]))
    for D in (ds, d10):
        g = e1[e1["model"] == f"hdc_bin_D{D}"]
        mac(f"EOneHdc{DWORD[D]}", f1(g["mean"].iloc[0]))
    g = e1[e1["model"] == "lda_float32"].set_index("bit")
    first_bad = [b for b in range(23) if g.loc[b, "mean"] < g.loc[0, "mean"] - 0.05]
    mac("EOneLdaFirstBadBit", first_bad[0] if first_bad else "none")
    # E2
    e2 = pd.read_csv(X / "e2_msb.csv")
    for f in BASE:
        for variant, tag in (("float32 exponent MSB (bit 30)", "Exp"), ("float32 sign (bit 31)", "Sign"),
                             ("int8 MSB (bit 7)", "IntMsb")):
            fmt = "int8" if "int8" in variant else "float32"
            g = e2[(e2["model"] == f"{f}_{fmt}") & (e2["variant"] == variant)].set_index("k")
            for k, kt in ((1, "One"), (10, "Ten"), (100, "Hundred"), (500, "FiveHundred")):
                mac(f"ETwo{tag}{FAM[f]}K{kt}", f1(g.loc[k, "mean"]))
    for D in (ds, d10):
        g = e2[e2["model"] == f"hdc_bin_D{D}"].set_index("k")
        for k, kt in ((1, "One"), (100, "Hundred"), (500, "FiveHundred")):
            mac(f"ETwoHdc{DWORD[D]}K{kt}", f1(g.loc[k, "mean"]))
    # E3
    th = pd.read_csv(X / "e3_theory.csv")
    mg = pd.read_csv(X / "e3_margins.csv").set_index("D")
    for D, g in th.groupby("D"):
        w = DWORD[int(D)]
        gg = g[g["p"] > 0]
        mac(f"EThreeMaxGapGauss{w}", f"{100 * np.max(np.abs(gg['measured'] - gg['pred_gauss'])):.1f}")
        mac(f"EThreeMaxGapBinom{w}", f"{100 * np.max(np.abs(gg['measured'] - gg['pred_binom'])):.1f}")
        mac(f"EThreeMeanGapBinom{w}", f"{100 * np.mean(np.abs(gg['measured'] - gg['pred_binom'])):.1f}")
        mac(f"EThreeLowPGauss{w}", f1(g[np.isclose(g['p'], 1e-5)]['pred_gauss'].iloc[0]))
        mac(f"EThreeClean{w}", f1(g[g['p'] == 0]['measured'].iloc[0]))
        mac(f"EThreeTies{w}", f"{100 * mg.loc[int(D), 'frac_zero']:.1f}")
        mac(f"EThreeMedMargin{w}", f"{mg.loc[int(D), 'median_norm_margin']:.3f}")
        mac(f"EThreeNegMargin{w}", f"{100 * mg.loc[int(D), 'frac_negative']:.1f}")
        inside = np.mean((g[g['p'] > 0]['pred_binom'] >= g[g['p'] > 0]['measured_lo']) &
                         (g[g['p'] > 0]['pred_binom'] <= g[g['p'] > 0]['measured_hi']))
        mac(f"EThreeBinomInside{w}", f"{int(round(inside * (g['p'] > 0).sum()))}")
    mac("EThreeNp", int((th["p"] > 0).sum() / th["D"].nunique()))
    mr = pd.read_csv(X / "e3_margins_retraining.csv").set_index("model")
    for D in (ds, d10):
        mac(f"MarginRetrain{DWORD[D]}", f"{mr.loc[f'hdc_bin_D{D}', 'median_margin_correct']:.3f}")
        mac(f"MarginSingle{DWORD[D]}", f"{mr.loc[f'hdc_bin_e0_D{D}', 'median_margin_correct']:.3f}")
        mac(f"SmallMarginRetrain{DWORD[D]}", f"{100 * mr.loc[f'hdc_bin_D{D}', 'frac_margin_below_0_01']:.0f}")
        mac(f"SmallMarginSingle{DWORD[D]}", f"{100 * mr.loc[f'hdc_bin_e0_D{D}', 'frac_margin_below_0_01']:.0f}")
    lq = load_json(X / "e10_lda_quantization.json")
    mac("ETenAccFloat", f1(lq["train_acc_float"]))
    mac("ETenAccInt", f1(lq["train_acc_int8"]))
    mac("ETenAccW", f1(lq["train_acc_int8_W_only"]))
    mac("ETenAccB", f1(lq["train_acc_int8_b_only"]))
    mac("ETenStepW", f"{lq['step_W']:.1f}")
    mac("ETenStepB", f"{lq['step_b']:.1f}")
    mac("ETenGap", f"{lq['median_top2_gap']:.1f}")
    mac("ETenFracGap", f"{100 * lq['frac_gap_below_step_W']:.0f}")
    mac("ETenErrMin", f"{lq['score_error_sd_min']:.0f}")
    mac("ETenErrMax", f"{lq['score_error_sd_max']:.0f}")
    pos = th[th["p"] > 0]
    mac("EThreeMaxGapGaussAll", f"{100 * np.max(np.abs(pos['measured'] - pos['pred_gauss'])):.1f}")
    mac("EThreeMaxGapBinomAll", f"{100 * np.max(np.abs(pos['measured'] - pos['pred_binom'])):.1f}")
    mac("EThreeMeanGapGaussAll", f"{100 * np.mean(np.abs(pos['measured'] - pos['pred_gauss'])):.1f}")
    # E4
    e4 = pd.read_csv(X / "e4_summary.csv").set_index("D")
    for D, r in e4.iterrows():
        w = DWORD[int(D)]
        mac(f"EFourRmse{w}", f"{r['rmse']:.4f}")
        mac(f"EFourSd{w}", f"{r['expected_sd_mean']:.4f}")
        mac(f"EFourCorr{w}", f"{r['corr']:.4f}")
        mac(f"EFourGaussRmse{w}", f"{r['gauss_rmse']:.4f}")
        mac(f"EFourMeanDev{w}", sg(r["mean_dev"], 4))
    e4a = pd.read_csv(X / "e4_angles.csv")
    mac("EFourNPairs", intc(len(e4a)))
    mac("EFourThetaMin", f"{e4a['theta_over_pi'].min():.2f}")
    mac("EFourThetaMax", f"{e4a['theta_over_pi'].max():.2f}")
    # E5
    e5 = pd.read_csv(X / "e5_input.csv")
    for kind, lv, tag in (("gaussian", 0.5, "GaussHalf"), ("gaussian", 0.2, "GaussFifth"),
                          ("dropout", 0.4, "DropForty"), ("dropout", 0.2, "DropTwenty"),
                          ("input_msb", 50, "MsbFifty"), ("input_msb", 200, "MsbTwoHundred"),
                          ("input_msb", 10, "MsbTen")):
        g = e5[(e5["corruption"] == kind) & np.isclose(e5["level"], lv)].set_index("model")
        for mdl in g.index:
            k = ("Hdc" + DWORD[int(mdl.split("D")[1])]) if mdl.startswith("hdc") else FAM[mdl]
            mac(f"EFive{tag}{k}", f1(g.loc[mdl, "mean"]))
    # E5(d): bit 30 (top exponent bit) of the float32 input, flipped in k features of every window
    fm = e5[e5["corruption"] == "input_float_msb"]
    for k, kt in ((1, "One"), (10, "Ten")):
        g = fm[np.isclose(fm["level"], k)].set_index("model")
        for mdl in g.index:
            key = ("Hdc" + DWORD[int(mdl.split("D")[1])]) if mdl.startswith("hdc") else FAM[mdl]
            mac(f"EFiveFloat{kt}{key}", f1(g.loc[mdl, "mean"]))
        base_ = g.loc[BASE, "mean"]
        hdc_ = g.loc[[m for m in g.index if m.startswith("hdc")], "mean"]
        mac(f"EFiveFloat{kt}BaseMin", f1(base_.min()))
        mac(f"EFiveFloat{kt}BaseMax", f1(base_.max()))
        mac(f"EFiveFloat{kt}HdcMin", f1(hdc_.min()))
        mac(f"EFiveFloat{kt}HdcMax", f1(hdc_.max()))
        # share of windows whose corrupted input holds an infinite value (a flipped feature that was exactly +-1)
        mac(f"EFiveFloat{kt}Nonfinite", f"{100 * g.loc[BASE, 'mean_frac_nonfinite'].max():.1f}")
        # upper bound if every window with a non-finite score had been classified correctly
        mac(f"EFiveFloat{kt}BaseBound", f1((g.loc[BASE, "mean"] + g.loc[BASE, "mean_frac_nonfinite"]).max()))
    # E5 drops from each model's own clean accuracy (pp)
    clean5 = e5[np.isclose(e5["level"], 0)].groupby(["corruption", "model"])["mean"].first()
    for kind, lv, tag in (("gaussian", 0.5, "GaussHalf"), ("dropout", 0.4, "DropForty"), ("input_msb", 100, "MsbHundred"),
                          ("input_msb", 200, "MsbTwoHundred")):
        g = e5[(e5["corruption"] == kind) & np.isclose(e5["level"], lv)].set_index("model")["mean"]
        for mdl in g.index:
            k = ("Hdc" + DWORD[int(mdl.split("D")[1])]) if mdl.startswith("hdc") else FAM[mdl]
            mac(f"EFiveLoss{tag}{k}", f"{100 * (clean5.loc[(kind, mdl)] - g.loc[mdl]):.1f}")
    # int8 input MSB: a flip moves one feature by exactly 128 steps (bounded); range of losses over all models
    for lv, tag in ((1, "MsbOne"), (10, "MsbTen"), (200, "MsbTwoHundred")):
        g = e5[(e5["corruption"] == "input_msb") & np.isclose(e5["level"], lv)].set_index("model")["mean"]
        loss = pd.Series({m: 100 * (clean5.loc[("input_msb", m)] - g.loc[m]) for m in g.index})
        mac(f"EFiveLoss{tag}Min", f"{loss.min():.1f}")
        mac(f"EFiveLoss{tag}Max", f"{loss.max():.1f}")
        mac(f"EFive{tag}AccMin", f1(g.min()))
    # E6 (operations)
    eff = pd.read_csv(X / "e6_efficiency.csv").set_index("model")
    for mdl, r in eff.iterrows():
        if mdl == "rbf_svm":
            continue
        k = key_of(mdl)
        mac(f"OpsMac{k}", intc(r["ops_mac"]))
        mac(f"OpsAdd{k}", intc(r["ops_add"]))
        mac(f"OpsBit{k}", intc(r["ops_bit"]))
    mac("BitsWithProjHdcFiveK", intc(eff.loc[f"hdc_bin_D{ds}", "n_bits_with_projection"]))
    mac("BitsWithProjHdcTenK", intc(eff.loc[f"hdc_bin_D{d10}", "n_bits_with_projection"]))
    # E7
    e7 = pd.read_csv(X / "e7_tests.csv")
    names = {0: "HdcVsBest", 1: "FlagVsBest", 2: "HdcVsNc", 3: "SingleVsNc", 4: "RetrainVsSingle",
             5: "BestFpVsInt", 6: "EightVsOne"}
    rows = []
    for i, r in e7.iterrows():
        t = names[i]
        mac(f"ESeven{t}Diff", sg(100 * r["diff"]))
        mac(f"ESeven{t}Lo", sg(100 * r["diff_ci_lo"]))
        mac(f"ESeven{t}Hi", sg(100 * r["diff_ci_hi"]))
        mac(f"ESeven{t}ClLo", sg(100 * r["diff_cluster_ci_lo"]))
        mac(f"ESeven{t}ClHi", sg(100 * r["diff_cluster_ci_hi"]))
        mac(f"ESeven{t}B", int(r["b_a_right_b_wrong"]))
        mac(f"ESeven{t}C", int(r["c_a_wrong_b_right"]))
        pv = r["p_exact"]
        mac(f"ESeven{t}P", "\\ensuremath{<10^{-6}}" if pv < 1e-6 else f"{pv:.2g}")
        ph = r["p_holm"]
        mac(f"ESeven{t}PHolm", "\\ensuremath{<10^{-6}}" if ph < 1e-6 else f"{ph:.2g}")
        short = {0: "HDC $\\DS$ vs LDA", 1: "HDC $D=10{,}000$ vs LDA", 2: "HDC $\\DS$ vs NC",
                 3: "HDC $\\DS$, $E=0$ vs NC", 4: "HDC $\\DS$: $E^\\star$ vs $E=0$", 5: "LDA: float32 vs int8",
                 6: "HDC $\\DS$: 8-bit vs 1-bit"}
        tiny = "\\ensuremath{<10^{-6}}"
        pv_txt = tiny if pv < 1e-6 else f"{pv:.2g}"
        ph_txt = tiny if ph < 1e-6 else f"{ph:.2g}"
        rows.append(f"{short[i]} & {f1(r['acc_a'])} & {f1(r['acc_b'])} & "
                    f"{sg(100 * r['diff'])} [{sg(100 * r['diff_ci_lo'])}, {sg(100 * r['diff_ci_hi'])}] & "
                    f"[{sg(100 * r['diff_cluster_ci_lo'])}, {sg(100 * r['diff_cluster_ci_hi'])}] & "
                    f"{int(r['b_a_right_b_wrong'])}/{int(r['c_a_wrong_b_right'])} & "
                    f"{pv_txt} & {ph_txt} \\\\")
    body = ("\\begin{tabular}{lrrrrrrr}\n\\toprule\nComparison (A vs B) & A (\\%) & B (\\%) & A$-$B (pp) [window CI] "
            "& [volunteer CI] & $b/c$ & $p$ & $p_{\\text{Holm}}$ \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write_table("T6_tests", body)
    # E8
    cm = load_json(X / "e8_confusion.json")
    for key, tag in ((f"hdc_bin_D{ds}_clean", "HdcClean"), (f"{best}_float32_clean", "BestClean"),
                     ([k for k in cm if "p0.1" in k][0], "HdcPTen")):
        M = np.array(cm[key], dtype=float)
        rec = np.diag(M) / M.sum(axis=1)
        for c, nm in enumerate(["Walk", "Up", "Down", "Sit", "Stand", "Lie"]):
            mac(f"EEight{tag}Rec{nm}", f1(rec[c]))
        off = M.copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(np.argmax(off), off.shape)
        mac(f"EEight{tag}TopPair", f"{ACTIVITY_NAMES[i].title()} $\\to$ {ACTIVITY_NAMES[j].title()}")
        mac(f"EEight{tag}TopPairShare", f"{100 * off[i, j] / off.sum():.0f}")
    rec = pd.read_csv(X / "e8_class_recall.csv")
    g = rec[rec["model"] == f"hdc_bin_D{ds}"]
    base = g[g["p"] == 0].set_index("class")["recall"]
    first = None
    for p in sorted(g["p"].unique()):
        if p == 0:
            continue
        cur = g[g["p"] == p].set_index("class")["recall"]
        drops = base - cur
        if (drops > 0.05).any():
            first = (p, int(drops.idxmax()))
            break
    if first:
        mac("EEightFirstP", fp(first[0]))
        mac("EEightFirstClass", ACTIVITY_NAMES[first[1]].title())
    # E9
    e9 = pd.read_csv(X / "e9_seeds.csv")
    for fam, tag in (("hdc_bin", "Hdc"), ("mlp_float32", "MlpFp"), ("mlp_int8", "MlpInt")):
        g = e9[e9["family"] == fam]
        mac(f"ENine{tag}AccMin", f1(g["clean_acc"].min()))
        mac(f"ENine{tag}AccMax", f1(g["clean_acc"].max()))
        mac(f"ENine{tag}AucMin", f"{g['auc'].min():.3f}")
        mac(f"ENine{tag}AucMax", f"{g['auc'].max():.3f}")
        p5 = g["p5_interp"].to_numpy()
        fin = p5[np.isfinite(p5)]
        mac(f"ENine{tag}PFiveMin", fp(fin.min()) if fin.size else "\\ensuremath{<10^{-5}}")
        mac(f"ENine{tag}PFiveMax", fp(fin.max()) if fin.size else "\\ensuremath{<10^{-5}}")
        mac(f"ENine{tag}NBelow", int(np.sum(~np.isfinite(p5))))
    rows = []
    for r in e9.itertuples():
        lab = (f"HDC 1-bit, $D={intc(ds)}$, projection seed {r.seed_value}" if r.family == "hdc_bin"
               else f"MLP ({r.family.split('_')[1]}), training seed {r.seed_value}")
        p5 = fp(r.p5_interp, "ok") if np.isfinite(r.p5_interp) else "\\ensuremath{<10^{-5}}"
        rows.append(f"{lab} & {f1(r.clean_acc)} & {p5} & {r.auc:.3f} \\\\")
    body = ("\\begin{tabular}{lrrr}\n\\toprule\nModel and seed & Clean (\\%) & p@5 (interp.) & AUC \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA6_seeds", body)


def nearest_mean(sel: dict) -> None:
    """E11, the instructor's question: how does nearest mean in a high dimension compare with the other methods?
    Validation (7 volunteer folds, results/tuning/nearest_mean_val.csv) and test (results/extras/e11_nearest_mean.csv).
    Table T7 shows both; rows that also appear in T3 take their numbers from clean_test.csv (they are identical)."""
    ds, d10, best = int(sel["D_star"]), int(sel["D_flagship"]), sel["best_baseline"]
    te = pd.read_csv(R / "extras" / "e11_nearest_mean.csv").set_index(["variant", "D"])
    va = pd.read_csv(R / "tuning" / "nearest_mean_val.csv").groupby(["variant", "D"])["val_acc"].mean()
    c = pd.read_csv(R / "final" / "clean_test.csv").set_index("model")
    hsel = pd.read_csv(R / "tuning" / "hdc_selection.csv").set_index("D")
    bsel = pd.read_csv(R / "tuning" / "baseline_selection.csv").set_index("model")
    Ds = sorted(int(d) for d in te.loc["lifted_real"].index)
    # the identities the table relies on: raw nearest mean = NC, binarized lifted mean = single-pass HDC
    assert np.isclose(te.loc[("raw", 0), "acc"], c.loc["nc_float32", "acc"])
    for D in (ds, d10):
        assert np.isclose(te.loc[("lifted_sign", D), "acc"], c.loc[f"hdc_bin_e0_D{D}", "acc"])
        assert np.isclose(va.loc[("lifted_sign", D)], hsel.loc[D, "mean_acc_no_retrain"])
    mac("NmRaw", f1(te.loc[("raw", 0), "acc"]))
    mac("ValNmRaw", f1(va.loc[("raw", 0)]))
    k = te.loc[("kernel_limit", -1)]
    mac("NmKernel", f1(k["acc"]))
    mac("NmKernelLo", f1(k["acc_ci_lo"]))
    mac("NmKernelHi", f1(k["acc_ci_hi"]))
    mac("ValNmKernel", f1(va.loc[("kernel_limit", -1)]))
    for D in Ds:
        w = DWORD[D]
        mac(f"NmReal{w}", f1(te.loc[("lifted_real", D), "acc"]))
        mac(f"NmSign{w}", f1(te.loc[("lifted_sign", D), "acc"]))
        mac(f"ValNmReal{w}", f1(va.loc[("lifted_real", D)]))
        mac(f"ValNmSign{w}", f1(va.loc[("lifted_sign", D)]))
    real = te.loc["lifted_real"]["acc"]
    mac("NmRealMax", f1(real.max()))
    # share of the gap between NC (no lifting) and the best baseline that the lifting closes, test and validation
    raw_t, kern_t, best_t = te.loc[("raw", 0), "acc"], k["acc"], c.loc[f"{best}_float32", "acc"]
    raw_v, kern_v, best_v = va.loc[("raw", 0)], va.loc[("kernel_limit", -1)], bsel.loc[best, "mean_acc"]
    mac("NmGapClosedTest", f"{100 * (kern_t - raw_t) / (best_t - raw_t):.0f}")
    mac("NmGapClosedVal", f"{100 * (kern_v - raw_v) / (best_v - raw_v):.0f}")
    mac("NmKernelGainTest", f"{100 * (kern_t - raw_t):.1f}")
    mac("NmKernelGainVal", f"{100 * (kern_v - raw_v):.1f}")
    mac("NmKernelToBest", f"{100 * (best_t - kern_t):.1f}")
    # same lifted vectors, other prototypes: retrained HDC minus the real-valued class means, at D* and D = 10,000,
    # and the share of the gap between those class means and the best baseline that retraining recovers
    for D in (ds, d10):
        real_d, hdc_d = te.loc[("lifted_real", D), "acc"], c.loc[f"hdc_bin_D{D}", "acc"]
        mac(f"NmRetrainOverReal{DWORD[D]}", f"{100 * (hdc_d - real_d):.1f}")
        mac(f"NmRetrainShare{DWORD[D]}", f"{100 * (hdc_d - real_d) / (best_t - real_d):.0f}")
    # validation, fold by fold: the limit against nearest centroid, and how close D = 20,000 gets to the limit
    vf = pd.read_csv(R / "tuning" / "nearest_mean_val.csv").pivot_table(index="fold", columns=["variant", "D"],
                                                                         values="val_acc")
    fold_gain = 100 * (vf[("kernel_limit", -1)] - vf[("raw", 0)])
    mac("ValNmFoldGainMin", f"{fold_gain.min():.1f}")
    mac("ValNmFoldGainMax", f"{fold_gain.max():.1f}")
    mac("ValNmFoldsBetter", int((fold_gain > 0).sum()))
    dmax = max(Ds)
    mac("NmLimitGapMaxD", f"{100 * abs(te.loc[('lifted_real', dmax), 'acc'] - k['acc']):.1f}")
    mac("ValNmLimitGapMaxFold", f"{(100 * (vf[('lifted_real', dmax)] - vf[('kernel_limit', -1)]).abs()).max():.1f}")
    # T7
    show = [D for D in (256, 1000, ds, d10, 20000) if D in Ds]

    def cell(acc: float, lo: float, hi: float) -> str:
        return f"{f1(acc)} [{f1(lo)}, {f1(hi)}]"

    def drow(label: str, D_txt: str, v: float, t: pd.Series) -> str:
        return f"{label} & {D_txt} & {f1(v)} & {cell(t['acc'], t['acc_ci_lo'], t['acc_ci_hi'])} \\\\"

    def dtxt(D: int) -> str:
        return f"{intc(D)} ($\\DS$)" if D == ds else intc(D)

    rows = [drow("Raw features (nearest centroid)", "--", va.loc[("raw", 0)], c.loc["nc_float32"]), "\\midrule"]
    for i, D in enumerate(show):
        rows.append(drow("Lifted, real-valued means" if i == 0 else "", dtxt(D), va.loc[("lifted_real", D)],
                         te.loc[("lifted_real", D)]))
    rows.append(drow("", "$\\infty$ (arc-cosine kernel)", va.loc[("kernel_limit", -1)], k))
    rows.append("\\midrule")
    for i, D in enumerate(show):
        t = c.loc[f"hdc_bin_e0_D{D}"] if f"hdc_bin_e0_D{D}" in c.index else te.loc[("lifted_sign", D)]
        rows.append(drow("Lifted, binarized means (= single-pass HDC)" if i == 0 else "",
                         dtxt(D), va.loc[("lifted_sign", D)], t))
    rows.append("\\midrule")
    for i, D in enumerate((ds, d10)):
        rows.append(drow("HDC with retraining" if i == 0 else "", dtxt(D), hsel.loc[D, "mean_acc"],
                         c.loc[f"hdc_bin_D{D}"]))
    rows.append("\\midrule")
    for fam in ["lda", "lr", "svm", "mlp"]:
        rows.append(drow(f"{SHORT[fam]} (float32)", "--", bsel.loc[fam, "mean_acc"], c.loc[f"{fam}_float32"]))
    # first column wraps, so a two-line group label stays in the first row of its group
    body = ("\\begin{tabular}{p{3.4cm}lrr}\n\\toprule\nClassifier & $D$ & Val.\\ acc.\\ (\\%) & "
            "Test acc.\\ (\\%) [95\\% CI] \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("T7_nearest_mean", body)


def val_vs_test(sel: dict) -> None:
    """Did validation predict test? Every model selected on validation, next to its single test result (TA8)."""
    ds, d10, best = int(sel["D_star"]), int(sel["D_flagship"]), sel["best_baseline"]
    hsel = pd.read_csv(R / "tuning" / "hdc_selection.csv").set_index("D")
    bsel = pd.read_csv(R / "tuning" / "baseline_selection.csv").set_index("model")
    c = pd.read_csv(R / "final" / "clean_test.csv").set_index("model")
    hdc_test = pd.Series({int(D): c.loc[f"hdc_bin_D{int(D)}", "acc"] for D in hsel.index})
    mac("DstarTestGap", f"{100 * (hdc_test.max() - hdc_test.loc[ds]):.1f}")
    mac("BestTestD", intc(hdc_test.idxmax()))
    fams = ["lda", "lr", "svm", "mlp", "rbf_svm"]
    base_test = pd.Series({f: c.loc["rbf_svm" if f == "rbf_svm" else f"{f}_float32", "acc"] for f in fams})
    top = base_test.drop("rbf_svm").idxmax()
    mac("BestTestBaseline", NAME[top])
    mac("BestBaselineTestGap", f"{100 * (base_test.loc[top] - base_test.loc[best]):.1f}")
    shifts = {f: 100 * (base_test.loc[f] - bsel.loc[f, "mean_acc"]) for f in fams}
    shifts["nc"] =100 * (c.loc["nc_float32", "acc"] - bsel.loc["nc", "mean_acc"])
    mac("ValTestShiftBaseMin", f"{min(shifts.values()):.1f}")
    mac("ValTestShiftBaseMax", f"{max(shifts.values()):.1f}")
    hshift = 100 * (hdc_test - hsel["mean_acc"].rename(index=int))
    mac("ValTestShiftHdcMin", sg(hshift.min()))
    mac("ValTestShiftHdcMax", sg(hshift.max()))
    rows = []
    for D in hsel.index:
        D = int(D)
        mark = " ($\\DS$)" if D == ds else (" (flagship)" if D == d10 else "")
        r = hsel.loc[D]
        rows.append(f"HDC 1-bit, $D={intc(D)}${mark} & {f1(r['mean_acc'])} $\\pm$ {f1(r['std_acc'])} & "
                    f"{f1(hdc_test.loc[D])} & {sg(100 * (hdc_test.loc[D] - r['mean_acc']))} \\\\")
    rows.append("\\midrule")
    for f in ["nc"] + fams:
        mdl = "rbf_svm" if f == "rbf_svm" else f"{f}_float32"
        lab_ = SHORT[f] if f == "rbf_svm" else f"{SHORT[f]} (float32)"
        if f == best:
            lab_ += " (best on val.)"
        r = bsel.loc[f]
        rows.append(f"{lab_} & {f1(r['mean_acc'])} $\\pm$ {f1(r['std_acc'])} & {f1(c.loc[mdl, 'acc'])} & "
                    f"{sg(100 * (c.loc[mdl, 'acc'] - r['mean_acc']))} \\\\")
    body = ("\\begin{tabular}{lrrr}\n\\toprule\nModel & Val.\\ acc.\\ (\\%) & Test acc.\\ (\\%) & Test $-$ val.\\ (pp) \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA8_val_vs_test", body)


def setup_numbers(cfg: dict) -> None:
    env = load_json(R / "environment.json")
    rt = load_json(R / "runtimes.json")
    mac("NTrials", cfg["faults"]["n_trials"])
    mac("NBoot", intc(cfg["stats"]["n_boot"]))
    mac("NFolds", cfg["validation"]["n_folds"])
    mac("NPGrid", len(cfg["faults"]["p_grid"]) - 1)
    mac("EThreeMc", cfg["extras"]["e3"]["mc_samples"])
    mac("PyVersion", env["python"])
    for pkg, nm in (("numpy", "Numpy"), ("scipy", "Scipy"), ("scikit-learn", "Sklearn"), ("pandas", "Pandas"),
                    ("matplotlib", "Matplotlib")):
        mac(f"Ver{nm}", env["packages"][pkg])
    mac("Cpu", env["cpu"])
    mac("RamGb", f"{env['ram_gb']:.0f}")
    total = 0.0
    for script, nm in (("00_download_data", "Data"), ("01_tune", "Tune"), ("02_final_fit_and_clean_test", "Final"),
                       ("03_fault_injection", "Faults"), ("04_extras", "Extras"), ("05_figures", "Figures")):
        if script in rt:
            mac(f"Rt{nm}", f"{rt[script]['seconds'] / 60:.1f}")
            total += rt[script]["seconds"]
    mac("RtTotal", f"{total / 60:.0f}")
    log = (R / "TEST_ACCESS_LOG.txt").read_text().strip().splitlines()
    entries = [ln for ln in log if not ln.startswith("#")]
    mac("NTestAccess", len(entries))
    rows = []
    for ln in entries:
        when, script, purpose = [x.strip() for x in ln.split("|", 2)]
        esc = lambda t: t.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")  # noqa: E731
        rows.append(f"{when.replace('T', ' ')} & \\texttt{{{esc(script)}}} & {esc(purpose)} \\\\")
    body = ("\\begin{tabular}{p{1.6cm}lp{5.4cm}}\n\\toprule\nTime & Script & Purpose \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write_table("TA7_test_access", body)


def main() -> None:
    cfg = load_config()
    with timer() as t:
        dataset()
        sel = validation(cfg)
        clean(sel)
        robustness(sel, cfg)
        extras(sel, cfg)
        nearest_mean(sel)
        val_vs_test(sel)
        setup_numbers(cfg)
        lines = ["% Generated by scripts/06_tables_and_numbers.py from results/. Do not edit by hand."]
        lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
        (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (GEN / "numbers.json").write_text(json.dumps(MACROS, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    record_runtime("06_tables_and_numbers", t["seconds"])
    print(f"{len(MACROS)} macros and {len(list(TAB.glob('*.tex')))} tables written in {t['seconds']:.1f} s")


if __name__ == "__main__":
    main()
