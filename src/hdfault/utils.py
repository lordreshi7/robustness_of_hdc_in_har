"""Shared helpers: project paths, configuration, JSON I/O, timing, threads, and environment info."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

ROOT: Path = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    """Return the project root (the folder that holds `src/`, `scripts/`, and `configs/`)."""
    return ROOT


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML configuration and check that every grid value is numeric.

    PyYAML reads strings such as ``1e-3`` as text, so a silent type error is possible;
    this check turns it into a loud one.
    """
    cfg_path = Path(path) if path is not None else ROOT / "configs" / "default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    numeric_lists = [
        cfg["hdc"]["D_grid"], cfg["hdc"]["epochs_grid"], cfg["faults"]["p_grid"],
        cfg["faults"]["report_p"], cfg["faults"]["auc_range"], cfg["baselines"]["lr"]["C"],
        cfg["baselines"]["svm"]["C"], cfg["baselines"]["mlp"]["H"], cfg["baselines"]["mlp"]["alpha"],
        cfg["extras"]["e2"]["k"], cfg["extras"]["e5"]["sigma"], cfg["extras"]["e5"]["dropout"],
    ]
    for values in numeric_lists:
        for v in values:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise TypeError(f"Non-numeric value {v!r} in configuration grid {values!r}")
    return cfg


def path_from_cfg(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a path entry of the configuration against the project root."""
    return ROOT / cfg["paths"][key]


def ensure_dir(path: str | Path) -> Path:
    """Create a folder (and parents) if needed and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars and arrays to plain Python types for JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: str | Path) -> None:
    """Write an object as indented JSON (numpy types converted)."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(obj), fh, indent=2)
        fh.write("\n")


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def now_iso() -> str:
    """Local time as an ISO-8601 string with seconds."""
    return datetime.now().isoformat(timespec="seconds")


@contextlib.contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Context manager that stores the elapsed wall-clock seconds in ``result['seconds']``."""
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def record_runtime(script: str, seconds: float, note: str = "") -> None:
    """Add or replace the runtime of one pipeline script in ``results/runtimes.json``."""
    path = ROOT / "results" / "runtimes.json"
    data: dict[str, Any] = load_json(path) if path.exists() else {}
    data[script] = {"seconds": round(float(seconds), 2), "finished": now_iso(), "note": note}
    save_json(data, path)


@contextlib.contextmanager
def limit_threads(n: int) -> Iterator[None]:
    """Limit BLAS/OpenMP threads inside the block (avoids oversubscription in parallel jobs)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=n):
        yield


def _sysctl(name: str) -> str:
    """Read one macOS sysctl value (empty string if unavailable)."""
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""


def environment_info() -> dict[str, Any]:
    """Library versions and hardware, for the reproducibility appendix."""
    import importlib.metadata as md

    packages = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "PyYAML", "python-pptx", "pytest", "tqdm",
                "joblib", "threadpoolctl"]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    blas = None
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg["Build Dependencies"]["blas"].get("name")
    except Exception:  # noqa: BLE001 - informational only
        blas = None
    mem_bytes = _sysctl("hw.memsize")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "n_cpu": os.cpu_count(),
        "ram_gb": round(int(mem_bytes) / 2**30, 1) if mem_bytes.isdigit() else None,
        "blas": blas,
        "packages": versions,
        "recorded": now_iso(),
    }


def trial_seed(base: int, *keys: int) -> int:
    """Deterministic 32-bit seed for one trial, derived from a base seed and integer keys.

    The same keys give the same seed for every model (common random numbers).
    """
    ss = np.random.SeedSequence([int(base), *[int(k) for k in keys]])
    return int(ss.generate_state(1, dtype=np.uint32)[0])
