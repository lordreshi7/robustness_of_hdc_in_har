"""Build submission/code.zip: code, tests, configs, README, requirements, Makefile, report source (with the figure PDFs
it needs), and the result tables (CSV/JSON/TXT). Excludes raw data, the virtual environment, caches, binary model
files, debug runs, course resources, and macOS metadata files (._*, .DS_Store). Checks the archive afterwards.

Usage: python scripts/08_make_submission.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdfault.utils import ROOT, record_runtime, timer  # noqa: E402

INCLUDE_FILES = ["README.md", "requirements.txt", "Makefile", "pyproject.toml", ".gitignore"]
INCLUDE_TREES = {
    "src": (".py",),
    "scripts": (".py",),
    "tests": (".py",),
    "configs": (".yaml",),
    "report": (".tex", ".bib", ".sty", ".json"),
    "results": (".csv", ".json", ".txt", ".log"),
    "figures": (".pdf",),
}
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", "debug", ".venv", "data", "Stories", "resources", "models",
                 "hdfault.egg-info"}
LATEX_JUNK = {".aux", ".bbl", ".blg", ".fdb_latexmk", ".fls", ".log", ".out", ".synctex.gz"}


def wanted(path: Path, top: str, suffixes: tuple[str, ...]) -> bool:
    """True if the file belongs in the archive."""
    name = path.name
    if name.startswith("._") or name == ".DS_Store":
        return False
    rel_parts = path.relative_to(ROOT).parts
    if any(part in EXCLUDE_PARTS for part in rel_parts):
        return False
    if top == "report" and path.suffix in LATEX_JUNK:
        return False
    if top == "figures" and path.parent != ROOT / "figures":    # skip figures/debug
        return False
    return path.suffix in suffixes


def main() -> None:
    with timer() as t:
        out = ROOT / "submission" / "code.zip"
        out.parent.mkdir(exist_ok=True)
        files: list[Path] = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
        for top, suffixes in INCLUDE_TREES.items():
            for path in sorted((ROOT / top).rglob("*")):
                if path.is_file() and wanted(path, top, suffixes):
                    files.append(path)
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in files:
                zf.write(path, arcname=str(Path("Final_Project") / path.relative_to(ROOT)))
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
        bad = [n for n in names if "/._" in n or n.endswith(".DS_Store") or "/data/" in n or ".venv" in n
               or "/Stories/" in n or "/resources/" in n]
        if bad:
            raise SystemExit(f"Archive contains excluded files: {bad[:5]}")
        for must in ("src/hdfault/faults.py", "scripts/03_fault_injection.py", "tests/test_faults.py", "Makefile",
                     "report/main.tex", "results/faults/s1_summary.csv", "results/TEST_ACCESS_LOG.txt"):
            if not any(n.endswith(must) for n in names):
                raise SystemExit(f"Archive is missing {must}")
    record_runtime("08_make_submission", t["seconds"])
    size_mb = out.stat().st_size / 2**20
    print(f"Wrote {out.relative_to(ROOT)}: {len(names)} files, {size_mb:.1f} MB, checked (no data, venv, ._*, .DS_Store)")


if __name__ == "__main__":
    main()
