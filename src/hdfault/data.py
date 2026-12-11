"""Loading UCI HAR (Anguita et al., 2013) with a guard on the official test set.

Only code that passes ``final=True`` can read the test split, and every such read is logged in
``results/TEST_ACCESS_LOG.txt`` (time, script, purpose).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ROOT, ensure_dir, now_iso

ACTIVITY_NAMES: list[str] = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SHORT_NAMES: list[str] = ["Walk", "Up", "Down", "Sit", "Stand", "Lie"]
N_FEATURES: int = 561
N_CLASSES: int = 6

DATASET_DIR: Path = ROOT / "data" / "raw" / "UCI HAR Dataset"
PROCESSED_DIR: Path = ROOT / "data" / "processed"
TEST_LOG: Path = ROOT / "results" / "TEST_ACCESS_LOG.txt"


@dataclass(frozen=True)
class Split:
    """One data split: features X (n x 561, float64), labels y in 0..5, and volunteer IDs."""

    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray

    @property
    def n(self) -> int:
        """Number of windows."""
        return int(self.X.shape[0])


def _read_matrix(path: Path) -> np.ndarray:
    """Read a whitespace-separated numeric text file into a float64 array."""
    return pd.read_csv(path, sep=r"\s+", header=None, engine="c", dtype=np.float64).to_numpy()


def _read_vector(path: Path) -> np.ndarray:
    """Read a one-column integer text file."""
    return pd.read_csv(path, sep=r"\s+", header=None, engine="c").to_numpy().ravel().astype(np.int64)


def read_activity_labels(dataset_dir: Path = DATASET_DIR) -> list[str]:
    """Activity names in label order (label 1 -> index 0)."""
    df = pd.read_csv(dataset_dir / "activity_labels.txt", sep=r"\s+", header=None)
    return [str(name) for name in df[1].tolist()]


def read_feature_names(dataset_dir: Path = DATASET_DIR) -> list[str]:
    """Feature names in column order. They are NOT unique (some bandsEnergy names repeat)."""
    names = []
    with open(dataset_dir / "features.txt", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                names.append(parts[1])
    return names


def _load_split_from_text(split: str, dataset_dir: Path) -> Split:
    """Parse one split from the original text files (labels 1..6 become 0..5)."""
    d = dataset_dir / split
    X = _read_matrix(d / f"X_{split}.txt")
    y = _read_vector(d / f"y_{split}.txt") - 1
    s = _read_vector(d / f"subject_{split}.txt")
    return Split(X=X, y=y, subjects=s)


def _load_split(split: str, dataset_dir: Path = DATASET_DIR, use_cache: bool = True) -> Split:
    """Load a split, using a binary cache in ``data/processed`` after the first parse (real dataset folder only)."""
    use_cache = use_cache and Path(dataset_dir) == DATASET_DIR
    cache = PROCESSED_DIR / f"{split}.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        return Split(X=z["X"], y=z["y"], subjects=z["subjects"])
    if not (dataset_dir / split).exists():
        raise FileNotFoundError(f"{dataset_dir / split} not found. Run scripts/00_download_data.py first.")
    sp = _load_split_from_text(split, dataset_dir)
    if use_cache:
        ensure_dir(PROCESSED_DIR)
        np.savez(cache, X=sp.X, y=sp.y, subjects=sp.subjects)
    return sp


def load_train(dataset_dir: Path = DATASET_DIR) -> Split:
    """The official training split: 7,352 windows from 21 volunteers."""
    return _load_split("train", dataset_dir)


def _caller_script() -> str:
    """Best-effort name of the script that called the test loader (for the access log)."""
    for frame in inspect.stack()[2:]:
        fname = Path(frame.filename)
        if fname.suffix == ".py" and "hdfault" not in fname.parts:
            try:
                return str(fname.resolve().relative_to(ROOT))
            except ValueError:
                return fname.name
    return "unknown"


def log_test_access(purpose: str, script: str | None = None, log_path: Path = TEST_LOG) -> None:
    """Append one line (time | script | purpose) to the test-access log."""
    ensure_dir(log_path.parent)
    new = not log_path.exists()
    with open(log_path, "a", encoding="utf-8") as fh:
        if new:
            fh.write("# Every read of the official UCI HAR test split (time | script | purpose)\n")
        fh.write(f"{now_iso()} | {script or _caller_script()} | {purpose}\n")


def load_test(final: bool = False, purpose: str = "", script: str | None = None,
              dataset_dir: Path = DATASET_DIR, log_path: Path = TEST_LOG) -> Split:
    """The official test split (2,947 windows, 9 volunteers). Raises unless ``final=True``.

    Every successful call is logged with its purpose.
    """
    if not final:
        raise PermissionError(
            "The official test set is locked. Only final-stage scripts (run with --final) may load it."
        )
    if not purpose:
        raise ValueError("State the purpose of the test-set access; it goes into the access log.")
    log_test_access(purpose, script=script, log_path=log_path)
    return _load_split("test", dataset_dir)
