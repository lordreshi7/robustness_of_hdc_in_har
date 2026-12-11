"""Volunteer-wise validation folds inside the official training split.

Windows overlap by 50% and come from the same people, so a random split by window would leak. We shuffle the
21 training volunteer IDs with a fixed seed and cut them into 7 folds of 3 volunteers each.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ensure_dir, load_json, save_json


def make_subject_folds(subjects: np.ndarray, n_folds: int = 7, seed: int = 5644) -> list[list[int]]:
    """Shuffle the unique volunteer IDs with ``seed`` and split them into ``n_folds`` equal groups."""
    ids = np.unique(subjects)
    if ids.size % n_folds != 0:
        raise ValueError(f"{ids.size} volunteers cannot be split into {n_folds} equal folds")
    per_fold = ids.size // n_folds
    perm = np.random.default_rng(seed).permutation(ids)
    return [sorted(int(v) for v in perm[i * per_fold:(i + 1) * per_fold]) for i in range(n_folds)]


def fold_indices(subjects: np.ndarray, folds: list[list[int]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each fold, (fitting indices, validation indices) into the training windows."""
    out = []
    for fold in folds:
        val_mask = np.isin(subjects, fold)
        out.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return out


def save_folds(folds: list[list[int]], subjects: np.ndarray, out_dir: Path, seed: int) -> None:
    """Write the folds (JSON) and the fold of every training window (CSV)."""
    ensure_dir(out_dir)
    save_json({"seed": seed, "n_folds": len(folds), "folds": folds}, out_dir / "folds.json")
    fold_of = {s: i for i, fold in enumerate(folds) for s in fold}
    pd.DataFrame({"window": np.arange(subjects.size), "volunteer": subjects,
                  "fold": [fold_of[int(s)] for s in subjects]}).to_csv(out_dir / "train_window_folds.csv", index=False)


def load_folds(out_dir: Path) -> list[list[int]]:
    """Read the saved folds."""
    return [list(map(int, f)) for f in load_json(out_dir / "folds.json")["folds"]]
