"""Download UCI HAR (UCI id 240, CC BY 4.0), unzip both zip levels into data/raw/, verify, and summarize.

Writes results/dataset_summary.csv, results/class_counts.csv, results/dataset_checksums.json, and
results/environment.json. The test split is read once here for an integrity check only (shapes, value range,
missing values, volunteer overlap, class counts); no model is trained or evaluated, and the read is logged.

Usage: python scripts/00_download_data.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hdfault.data import (ACTIVITY_NAMES, DATASET_DIR, load_test, load_train, read_activity_labels,  # noqa: E402
                          read_feature_names)
from hdfault.utils import ROOT, ensure_dir, environment_info, load_config, record_runtime, save_json, timer  # noqa: E402

REQUIRED = ["features.txt", "activity_labels.txt", "train/X_train.txt", "train/y_train.txt", "train/subject_train.txt",
            "test/X_test.txt", "test/y_test.txt", "test/subject_test.txt"]


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, attempts: int = 3) -> None:
    """Download a URL to a file, retrying a few times."""
    for attempt in range(1, attempts + 1):
        try:
            print(f"Downloading {url} (attempt {attempt}) ...")
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.rename(dest)
            return
        except OSError as err:  # network errors
            print(f"  failed: {err}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Download failed after {attempts} attempts: {url}")


def extract(outer_zip: Path, raw_dir: Path) -> Path:
    """Unzip the outer archive, then the inner 'UCI HAR Dataset.zip', skipping macOS metadata."""
    with zipfile.ZipFile(outer_zip) as zf:
        inner_names = [n for n in zf.namelist() if n.endswith("UCI HAR Dataset.zip") and "__MACOSX" not in n]
        if not inner_names:
            raise RuntimeError(f"No 'UCI HAR Dataset.zip' inside {outer_zip}: {zf.namelist()[:10]}")
        zf.extract(inner_names[0], raw_dir)
    inner = raw_dir / inner_names[0]
    with zipfile.ZipFile(inner) as zf:
        members = [m for m in zf.namelist() if "__MACOSX" not in m and "/._" not in m and not m.startswith("._")]
        zf.extractall(raw_dir, members=members)
    return inner


def verify_and_summarize(results_dir: Path) -> None:
    """Run the integrity assertions and write the dataset summary tables."""
    tr = load_train()
    te = load_test(final=True, purpose="integrity check only (shapes, value range, NaN, volunteer overlap, "
                                       "class counts); no model trained or evaluated")
    assert tr.X.shape == (7352, 561), tr.X.shape
    assert te.X.shape == (2947, 561), te.X.shape
    assert set(np.unique(tr.y)) == set(range(6)) and set(np.unique(te.y)) == set(range(6))
    s_tr, s_te = set(np.unique(tr.subjects)), set(np.unique(te.subjects))
    assert len(s_tr) == 21 and len(s_te) == 9 and not (s_tr & s_te), (len(s_tr), len(s_te), s_tr & s_te)
    for name, sp in [("train", tr), ("test", te)]:
        assert not np.isnan(sp.X).any(), f"NaN in {name}"
        assert sp.X.min() >= -1.0 and sp.X.max() <= 1.0, f"{name} features outside [-1, 1]"
    labels = read_activity_labels()
    assert labels == ACTIVITY_NAMES, labels
    names = read_feature_names()
    assert len(names) == 561
    n_dup_names = len(names) - len(set(names))

    rows, count_rows = [], []
    for name, sp in [("train", tr), ("test", te)]:
        counts = np.bincount(sp.y, minlength=6)
        rows.append({"split": name, "n_windows": sp.n, "n_volunteers": len(np.unique(sp.subjects)),
                     "n_features": sp.X.shape[1], "feature_min": float(sp.X.min()), "feature_max": float(sp.X.max()),
                     "n_nan": int(np.isnan(sp.X).sum()),
                     "volunteers": " ".join(str(v) for v in sorted(np.unique(sp.subjects)))})
        for c, cnt in enumerate(counts):
            count_rows.append({"split": name, "class_index": c, "activity": ACTIVITY_NAMES[c], "count": int(cnt),
                               "fraction": float(cnt / sp.n)})
    summary = pd.DataFrame(rows)
    summary["n_duplicate_feature_names"] = n_dup_names
    summary.to_csv(results_dir / "dataset_summary.csv", index=False)
    pd.DataFrame(count_rows).to_csv(results_dir / "class_counts.csv", index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(count_rows).pivot(index="activity", columns="split", values="count"))
    print(f"Duplicate feature names: {n_dup_names}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download and extract again")
    args = parser.parse_args()
    cfg = load_config()
    raw_dir = ensure_dir(ROOT / cfg["paths"]["raw"])
    results_dir = ensure_dir(ROOT / cfg["paths"]["results"])
    with timer() as t:
        outer = raw_dir / "human+activity+recognition+using+smartphones.zip"
        if args.force or not outer.exists():
            download(cfg["data"]["url"], outer)
        if args.force or not all((DATASET_DIR / f).exists() for f in REQUIRED):
            inner = extract(outer, raw_dir)
        else:
            inner = raw_dir / "UCI HAR Dataset.zip"
        missing = [f for f in REQUIRED if not (DATASET_DIR / f).exists()]
        if missing:
            raise RuntimeError(f"Missing files after extraction: {missing}")
        save_json({"outer_zip": outer.name, "outer_sha256": sha256(outer), "outer_bytes": outer.stat().st_size,
                   "inner_zip": inner.name, "inner_sha256": sha256(inner) if inner.exists() else None,
                   "inner_bytes": inner.stat().st_size if inner.exists() else None, "source": cfg["data"]["url"]},
                  results_dir / "dataset_checksums.json")
        verify_and_summarize(results_dir)
        save_json(environment_info(), results_dir / "environment.json")
    record_runtime("00_download_data", t["seconds"])
    print(f"Done in {t['seconds']:.1f} s")


if __name__ == "__main__":
    main()
