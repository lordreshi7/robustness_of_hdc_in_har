# How Many Bits Can You Lose? Robustness of Hyperdimensional Computing to Memory Errors in Human Activity Recognition

EECE 5644 (Introduction to Machine Learning and Pattern Recognition), Northeastern University, Fall 2026.
Team: Tanay Mihani, Saket Ram Santhanam, Shubham Bagdare, Mohammad Ahmed.

We compare binary hyperdimensional computing (HDC) with nearest centroid, LDA, logistic regression, a linear SVM,
and an MLP (each stored as float32 and int8) under one fault model: every stored bit flips independently with
probability p (30 trials per p), on the UCI HAR dataset split by volunteer. Controls separate the sources of
robustness (dimension, 1-bit storage, averaged prototypes, lifting, retraining). The report is
`submission/EECE5644_Final_Project_Report.pdf`; every number in it is written by a script from `results/`.

**Headline results** (test set, scenario S1): binary HDC keeps its accuracy (within 5 points) up to p ≈ 0.15 at
D = 10,000, about 25 times the flip rate the most robust baseline (int8 nearest centroid) tolerates; float32
baselines fail at p ≤ 1e-4. The same HDC model with 8-bit prototypes fails at p ≈ 2e-3, so 1-bit storage is the main
source of robustness. HDC costs 3.2 to 5.2 points of clean accuracy against LDA, logistic regression, the linear SVM,
and the MLP (92.7% at D = 10,000 vs 96.0-96.7%), while it is 7 to 8 points more accurate than nearest centroid.
A nearest-class-mean rule on the lifted vectors (the instructor's question) reaches 88.0% at D = 10,000 and
88.4% as D → ∞, against 84.5% without lifting. One flip of the top exponent bit in one float32 input
feature breaks every model, HDC included: HDC's robustness protects the stored model, not the input.

## Setup

The project folder name contains `&`, so always quote paths in the shell. On an external drive, make the virtual
environment with copies, not symlinks.

```bash
cd "/path/to/ML&Pattern_Recogination/Final_Project"
make setup            # python3.11 -m venv --copies .venv; pip install -r requirements.txt; pip install -e .
```

Requirements: Python 3.11, and a TeX distribution with `latexmk` and `pdflatex` (TeX Live / MacTeX) for the report.
All Python packages are pinned in `requirements.txt` (NumPy, SciPy, pandas, scikit-learn, Matplotlib, python-pptx,
PyYAML, pytest, tqdm). PyTorch is not used.

## Data

```bash
make data             # downloads the UCI HAR zip (UCI id 240, CC BY 4.0), unzips both levels into data/raw/, verifies
```

`data/` is not part of the code archive. The download script checks shapes (7,352 x 561 and 2,947 x 561), the six
classes, the 21/9 volunteer split without overlap, the feature range [-1, 1], and missing values, and writes
`results/dataset_summary.csv` and `results/class_counts.csv`.

## Run everything

```bash
make all              # data, test, tune, final, extras, figures, tables, report, slides, zip
```

Or step by step:

| Command | Script | What it does | Runtime on the M2 |
|---|---|---|---|
| `make test` | `pytest` | 60 unit tests (bit flips, quantization, HDC identities, forward passes, splits, test-set guard, statistics) | ~5 s |
| `make tune` | `scripts/01_tune.py` | validation-only selection on 7 volunteer folds; D* by the pre-registered 0.5-pp rule; nearest-mean analysis on the same folds | ~6 min |
| `make debug` | `scripts/02-04 --validation` | dry run of the final stage on validation fold 0 (never reads the test set) | ~1 min |
| `make final` | `scripts/02_final_fit_and_clean_test.py --final`, `scripts/03_fault_injection.py --final` | refit, clean test metrics, scenarios S1 and S2 | ~4 min |
| `make extras` | `scripts/04_extras.py --final` | E1-E11 (bit position, MSB flips, theory, angles, input corruption incl. float32 input flips, efficiency, tests, confusion, seeds, LDA int8 diagnostic, nearest mean with and without lifting) | ~4 min |
| `make figures` | `scripts/05_figures.py` | all figures from saved results (PDF for the report, 300-dpi PNG for the slides) | ~10 s |
| `make tables` | `scripts/06_tables_and_numbers.py` | LaTeX tables and `report/generated/numbers.tex` (every number in the text) | <1 s |
| `make report` | `latexmk` in `report/` | builds the PDF and copies it to `submission/` | ~20 s |
| `make slides` | `scripts/07_build_slides.py` | the deck, speaker notes, and Q&A preparation | <1 s |
| `make zip` | `scripts/08_make_submission.py` | `submission/code.zip` | <1 s |

The full pipeline takes about 15 minutes on a base MacBook Pro (Apple M2, 8 GB RAM), most of it in tuning.

## Test-set discipline

`hdfault.data.load_test` raises an error unless it is called with `final=True`, and every access is appended to
`results/TEST_ACCESS_LOG.txt` with the time, the script, and the purpose. Only the scripts run with `--final` pass
`final=True`; the download script reads the test files once for an integrity check (no model involved), which is also
logged. All hyperparameters are chosen on validation folds split by volunteer.

## Layout

```
src/hdfault/     library: data, splits, hdc, baselines, quantize, faults, evaluate, stats, stage, plotting, utils
scripts/         00-08 numbered pipeline (thin wrappers around the library)
tests/           pytest suite
configs/         default.yaml: grids, seeds, trial counts, paths
results/         every raw number (CSV/JSON), the test-access log, runtimes, environment
figures/         every figure (made by scripts/05_figures.py)
report/          LaTeX source (NeurIPS 2026 style, preprint mode); generated/ holds numbers.tex and tables
slides/          the deck, speaker notes, Q&A preparation
submission/      the report PDF and code.zip
```

## Reproducibility

Fixed seeds (in `configs/default.yaml`) control the folds, the projection matrix, the retraining order, the model fits,
every fault trial (each trial's seed is stored next to its result), the input corruptions, and the bootstrap.
`results/environment.json` records the library versions and the hardware.

## AI assistance

<!-- AI-use statement: left blank on purpose; added by the team at submission. -->
