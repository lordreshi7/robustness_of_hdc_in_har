# Project guide: running, understanding, and dividing the work

*How Many Bits Can You Lose? Robustness of Hyperdimensional Computing to Memory Errors in Human Activity Recognition*
EECE 5644, Fall 2026. Repository: https://github.com/lordreshi7/robustness_of_hdc_in_har

Team-only file in `team/`; the team removes `team/` before submission.

This guide has four parts:

1. [Do you need to run it?](#1-do-you-need-to-run-it)
2. [How to run it on Windows, step by step](#2-how-to-run-it-on-windows-step-by-step)
3. [What happens at each step, and how to read its output](#3-what-happens-at-each-step-and-how-to-read-its-output)
4. [Dividing the work among four people](#4-dividing-the-work-among-four-people)

---

## 1. Do you need to run it?

No. Every result, figure, table, and number in the report is already saved in the repository (`results/`,
`figures/`, `report/generated/`). The report compiles from those files without running any Python.

Run it if you want to:
- check that the code works and reproduces the numbers (good preparation for questions in the video);
- understand the pipeline by watching it;
- change something and see the effect (in a separate copy only, see the warning below).

> **Warning: never run the `--final` scripts inside the folder you push to GitHub.**
> Every `--final` run (scripts 02, 03, 04) appends a line to `results/TEST_ACCESS_LOG.txt`. The report says that log
> has exactly 8 entries (Table 16). The download script (00) also logs one line. A rerun on another computer can also
> shift some saved numbers slightly and regenerate the tables and figures. Always clone or copy the repository into a
> separate folder for experiments (e.g. `local_run/`), and never push from that folder.

---

## 2. How to run it on Windows, step by step

The team's `Makefile` assumes macOS/Linux (`make`, `.venv/bin/python`). On Windows, run the same commands directly.
Everything below was tested on a Windows 11 laptop with Python 3.13: see [the test run](#tested-on-windows).

### 2.1 Requirements

| What | Why | Needed for |
|---|---|---|
| Python 3.11 or newer (3.13 works) | Runs the pipeline | Everything |
| Internet access, once | Downloads the dataset (about 60 MB) from the UCI repository | Step 2 |
| ~1 GB free disk (the unpacked dataset alone is about 390 MB) | Dataset, virtual environment, saved models | Everything |
| A LaTeX distribution (MiKTeX or TeX Live) with `latexmk` | Builds the PDF locally | Only step 11; Overleaf is easier |
| PowerPoint | Opens and records the slides | The video |

No GPU is needed; PyTorch is not used.

### 2.2 Make a separate working copy

In PowerShell:

```powershell
cd "<a folder outside your normal clone of the repository>"
git clone https://github.com/lordreshi7/robustness_of_hdc_in_har local_run
cd local_run
```

### 2.3 Create the environment (once, ~2 minutes)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
$env:PYTHONIOENCODING = "utf-8"      # set this in every new PowerShell window before running scripts
```

`pip install -e .` installs the project's own library (`src/hdfault`) so the scripts can import it.

### 2.4 The steps, in order

Run them from the `local_run` folder. Each step only reads files the earlier steps wrote.

| # | Command | What it does | Time here | Reads test set? |
|---|---|---|---|---|
| 1 | `.venv\Scripts\python -m pytest` | 60 unit tests (5 are skipped until step 2) | ~25 s | No |
| 2 | `.venv\Scripts\python scripts\00_download_data.py` | Downloads and checks UCI HAR | ~20 s | Once, integrity check only (logged) |
| 3 | `.venv\Scripts\python -m pytest` | Run again: now all 60 pass | ~30 s | No |
| 4 | `.venv\Scripts\python scripts\01_tune.py` | Chooses every setting on validation folds | ~22 min (Mac: 5) | **No** |
| 5 (optional) | `.venv\Scripts\python scripts\02_final_fit_and_clean_test.py --validation` then `03_fault_injection.py --validation --trials 3` then `04_extras.py --validation --trials 3` | Dry run of the final stage on a validation fold | ~1-2 min | No |
| 6 | `.venv\Scripts\python scripts\02_final_fit_and_clean_test.py --final` | Refits every model, clean test accuracy | ~1 min | **Yes** (logged) |
| 7 | `.venv\Scripts\python scripts\03_fault_injection.py --final` | Main experiment: bit flips, S1 and S2 | ~7 min (Mac: 4) | **Yes** (logged) |
| 8 | `.venv\Scripts\python scripts\04_extras.py --final` | Extra experiments E1-E11 | ~11 min (Mac: 5) | **Yes** (logged) |
| 9 | `.venv\Scripts\python scripts\05_figures.py` | All figures from saved results | ~15 s | No |
| 10 | `.venv\Scripts\python scripts\06_tables_and_numbers.py` | All LaTeX tables and every number in the text | <1 s | No |
| 11 | `cd report; latexmk -pdf main.tex` | Builds the report PDF (needs LaTeX) | ~20 s | No |
| 12 | `.venv\Scripts\python scripts\07_build_slides.py` | Builds the slide deck from the figures and numbers | <1 s | No |
| 13 | `.venv\Scripts\python scripts\08_make_submission.py` | Builds `submission/code.zip` | <1 s | No |

To check your rerun against the team's results, compare your `report/generated/numbers.json` with the one in the
repository (every number in the report is in that file):

```powershell
git diff --stat
git diff report/generated/numbers.json
```

### Tested on Windows

Full pipeline run on 2026-12-11 on a team laptop (Windows 11, Intel 12th-gen, 16 threads, 16 GB RAM, Python 3.13.7) in a
separate copy (`local_run/`). The repository was not touched.

- **All 60 unit tests pass.**
- **Every step ran.** Total about **41 minutes** (the team's M2 MacBook: 15). Tuning of the baselines is the slow part.
  Step 10 needed one workaround for a Windows bug (see 2.5); LaTeX (step 11) was not run here.
- **Every choice reproduced exactly**: D\* = 5,000, the same retraining epochs, the same hyperparameters for every
  baseline, LDA best on validation.
- **The headline results reproduced exactly**: HDC at D = 10,000 clean accuracy 92.7%, p@5 = 0.147, 25 times the best
  baseline (int8 nearest centroid, p@5 unchanged); at p = 0.1 HDC 89.7% vs 58.3%; the MSB flip in logistic regression
  96.1% → 44.4%; HDC after 500 flips 90.4%; nearest mean 84.5% / 88.0% / 88.4%; the theory within 1.6 points.
- **Small differences elsewhere.** Of the 237 numbers in the report text, 49 changed. About 20 are hardware, Python
  version, and run times. The rest move by 0.1-0.4 points, for example HDC at D\* 91.5% → 91.4% (two test windows),
  logistic regression int8 AUC 0.609 → 0.615, and the p@5 of HDC at D\* 0.0843 → 0.0905 (inside the team's 95%
  interval). Two statistics moved more but keep the same conclusion: the McNemar p-value for 8-bit vs 1-bit HDC on clean
  data 0.52 → 0.94 (no significant difference either way), and LDA without shrinkage 17.3% → 18.1% (chance either way).
- **Why the differences:** Windows uses a different math library (OpenBLAS instead of Apple Accelerate), so a few
  floating-point sums round differently. A handful of windows sit exactly at a decision boundary and switch class. This
  is normal, and it is why the report's numbers must come from the team's original run and never be regenerated in the
  pushed folder.

### 2.5 Common problems

| Problem | Fix |
|---|---|
| `UnicodeEncodeError` when a script prints | Run `$env:PYTHONIOENCODING = "utf-8"` in that PowerShell window first |
| `ModuleNotFoundError: hdfault` | You skipped `pip install -e .`, or you are not using `.venv\Scripts\python` |
| "Run with --final ... or --validation" | You ran script 02, 03 or 04 without a flag. This is the guard working |
| `PermissionError` when loading the test set | Code called the test loader without `final=True`. This is the guard working |
| Script 02 fails with `FileNotFoundError` on `selection_summary.json` | Run step 4 (`01_tune.py`) first |
| 5 tests skipped | Normal before step 2: they need the dataset |
| Script 06 fails: `TypeError: unsupported format string passed to NoneType.__format__` (on `ram_gb`) | Windows bug in the team's code: it reads the RAM size with a macOS-only command, so `results/environment.json` has `"ram_gb": null`. In your experiment copy only, replace `null` with your RAM in GB (e.g. `16`) and run script 06 again. Tell the team; do not change the pushed code without them |
| `make` is not recognized | Normal on Windows: use the commands in the table above |

---

## 3. What happens at each step, and how to read its output

### 3.0 The idea in one paragraph

A wearable can save energy by running its memory at a lower voltage, but then stored bits flip at random. In a 32-bit
float, one flip of the top exponent bit turns 0.01 into about 3.4 × 10³⁶, and the model silently computes with that.
Hyperdimensional computing (HDC) stores each class as a long vector of bits and is said to tolerate such flips. We
test that claim fairly: HDC and five standard classifiers get the same faults, on the same test data, with the same
number of trials. Then we ask *why* HDC is robust, with controls that change one design factor at a time.

### 3.1 The code layout

```
configs/default.yaml   every setting: seeds, D grid, hyperparameter grids, p grid, number of trials
src/hdfault/           the library (the "engine")
  data.py              loads UCI HAR; the test loader refuses to run without final=True and logs every access
  splits.py            7 validation folds of 3 volunteers each
  hdc.py               HDC encoder, training, retraining, prediction; the 8-bit HDC control
  baselines.py         nearest centroid, LDA, logistic regression, linear SVM, MLP, RBF-SVM
  quantize.py          storage formats: float32, int8, 1-bit; a model in memory = a "StoredModel"
  faults.py            the bit-flip engine: XOR with a random mask on the stored bits
  evaluate.py          forward passes of every model from its stored (possibly faulty) bits
  stats.py             confidence intervals, p@5, robustness AUC, McNemar tests, bootstrap
  stage.py             the final stage: refit the chosen models on all training data
  plotting.py          shared figure style
scripts/00-08          the pipeline, run in numeric order
tests/                 60 unit tests
results/               every saved number (CSV/JSON) and the test-access log
figures/               every figure (PDF for the report, PNG for slides)
report/                LaTeX source; report/generated/ is written by script 06
```

### 3.2 Step by step

#### Step 1: unit tests (`pytest`)

**What happens:** 60 small checks that the building blocks do what the report says. For example: flipping bit 30 of
0.01 gives about 3.4 × 10³⁶; flipping the same bits twice restores the model; the fraction of flipped bits at probability p matches p; for ±1 vectors the
Hamming distance equals (D − dot product) / 2; int8 quantization round-trips within half a step; the test loader
refuses to run without `final=True`.

**How to read it:** `60 passed` means the engine is sound. A failure points to the exact module.

#### Step 2: data (`00_download_data.py`)

**What happens:** Downloads UCI HAR from the UCI repository, unzips it into `data/raw/`, and checks it: 7,352 × 561
training and 2,947 × 561 test windows, 6 classes, 21 training and 9 test volunteers with no overlap, features in
[−1, 1], no missing values. `features.txt` has 84 duplicated names, so the code uses column positions.

**Outputs:** `results/dataset_summary.csv`, `results/class_counts.csv` (report Table 1), and checksums.

**Why it matters:** The split is **by volunteer**. Windows overlap by 50% and come from the same people, so splitting
by window would leak information and overstate accuracy. Every model is tested on people it has never seen.

#### Step 4: tuning on validation only (`01_tune.py`)

**What happens:**
1. The 21 training volunteers are shuffled into **7 folds of 3 people** (`results/splits/folds.json`).
2. **HDC sweep:** for every D in {256, 512, 1000, 2000, 5000, 10000, 20000} and every number of retraining epochs in
   {0, 1, 2, 3, 5, 10, 20}, train on 6 folds and test on the 7th, 7 times.
3. **D\* rule, fixed in advance:** the smallest D whose mean validation accuracy is within 0.5 points of the best.
   Result: **D\* = 5,000**. D = 10,000 (the proposal's setting) is also reported.
4. **Baselines:** grid search per model: LDA shrinkage, the C of logistic regression and the SVM, the MLP's hidden
   size and regularization, the RBF-SVM's C and γ. Nearest centroid has no setting.
5. **E11 on validation:** the nearest-mean analysis (the instructor's question) on the same folds.

**Outputs:** `results/tuning/` (`hdc_sweep.csv`, `hdc_selection.csv`, `baselines_cv.csv`, `baseline_selection.csv`,
`selection_summary.json`). Report: Table 2, Figure 2, appendix Tables 8-9.

**How to read it:** `selection_summary.json` lists every chosen setting. Figure 2 (`F2_validation_vs_D`) shows
validation accuracy rising with D and flattening after about 5,000.

**Why it matters:** This answers the instructor's feedback: choose D on validation, touch the test set only at the end.

#### Step 5 (optional): dry run (`--validation`)

Runs the exact final-stage code with validation fold 0 as a pseudo-test set (outputs in `results/debug/`). The team
used it to catch bugs before reading the test set.

#### Step 6: final fit and clean test (`02_final_fit_and_clean_test.py --final`)

**What happens:** Every chosen model is refit on all 7,352 training windows and evaluated on the 2,947 test windows,
with no faults. Each model is also stored in its formats: float32 and int8 for the baselines, 1-bit for HDC, 8-bit
for the HDC control.

**Outputs:** `results/final/clean_test.csv`, `clean_predictions.csv`. Report: Table 3.

**How to read it:** clean accuracy and macro-F1 per model. HDC: 91.5% (D\*), 92.7% (D = 10,000). LDA, logistic
regression, SVM, MLP: 96.0-96.7%. Nearest centroid: 84.5%. **HDC costs 3-5 points of clean accuracy.** int8 costs
≤ 0.2 points, except LDA, which collapses (explained by E10).

#### Step 7: the main experiment (`03_fault_injection.py --final`)

**What happens:** The core of the project.
- A model in memory is a list of bits. A fault pattern flips **each stored bit independently with probability p**
  (the faulty model stores `b XOR e`).
- p ∈ {0, 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻², 0.05, 0.1, 0.2, 0.3, 0.4}, **30 random trials** per (model, p).
- Same p, same test windows, same number of trials for every model. A model with more stored bits gets more flips at
  the same p, as it would in the same faulty memory.
- **Scenario S1 (main):** only the prototypes (HDC) or weights and biases (baselines) are hit. The HDC projection
  matrix is not hit, because hardware can regenerate it from a seed.
- **Scenario S2 (worst case for HDC):** a stored copy of the projection matrix is hit too.
- **Protected (never hit):** int8 scales, the HDC centering vector, the code.
- If a flip creates NaN or infinity in a window's scores, that window counts as wrong.

**Outputs:** `results/faults/s1_trials.csv` (every trial), `s1_curves.csv` (mean and 95% interval per p),
`s1_summary.csv` (p@5 and AUC per model), and the same for S2. Report: Figures 3-5, Table 5.

**How to read it:**
- **Accuracy vs p curve (Figure 3):** flat is good. Float32 baselines collapse by p = 10⁻⁴. int8 baselines last
  longer but lose 5 points before p = 1%. HDC stays flat for much longer.
- **p@5:** the largest p at which a model is still within 5 points of its own clean accuracy. HDC: 0.084 (D\*) and
  0.147 (D = 10,000). The most robust baseline (int8 nearest centroid): 5.8 × 10⁻³. **That is 25 times lower.**
- **Robustness AUC:** the average accuracy over p from 10⁻⁴ to 0.4 on a log scale. 1.0 means perfect at every p.
- **At p = 0.1:** HDC keeps 89.7%, the best baseline 58.3%.

**The controls (Figure 5): why is HDC robust?**

| Control | Comparison | Finding |
|---|---|---|
| 1-bit storage | Same HDC model, prototypes stored as 1 bit vs 8 bits | **Main cause.** 8-bit HDC fails at p ≈ 2.2 × 10⁻³, like the int8 baselines |
| Dimension | HDC across D = 256 … 20,000 | Second cause. AUC rises from 0.798 to 0.913 |
| Averaged prototype | int8 nearest centroid vs int8 LR/SVM | Helps: nearest centroid is the most robust baseline |
| Lifting | 8-bit HDC vs int8 nearest centroid | No robustness gain seen from the lifting itself |
| Retraining | HDC with vs without retraining | +4.3 points accuracy, but less robust at high p (it shrinks the margins) |
| S2 | Projection matrix also faulty | Some loss (AUC 0.908 → 0.879), still far ahead of every baseline |

**Intuition:** a flipped prototype bit changes one of D "votes" by 2. A flipped high bit of an int8 value moves that
value by 128 steps, and a flipped float32 exponent bit can multiply it by 2¹²⁸.

#### Step 8: extra experiments (`04_extras.py --final`)

| Exp. | Question | Answer | Report |
|---|---|---|---|
| E1 | Which bit position hurts? | float32: the top exponent bit (bit 30) destroys most models. int8: bit 7. HDC: all bits equal | Fig. 6 |
| E2 | Does one MSB flip break a model? (instructor) | One bit-30 flip in one weight: logistic regression 96.1% → 44.4%. HDC after 500 random flips: 90.4% | Fig. 7 |
| E3 | Can theory predict HDC's curve? | A Gaussian model of the faulty Hamming distances is within 1.6 points everywhere; robustness grows like √D | Fig. 8 |
| E4 | Does the encoding keep angles? | Hamming/D ≈ θ/π; the error shrinks with D | Fig. 11 |
| E5 | What about noisy sensors instead of faulty memory? | No consistent HDC advantage. One bit-30 flip in a float32 *input* feature breaks every model, HDC included (16.8-20.1%) | Fig. 9 |
| E6 | Memory and speed? | HDC at D\* stores 30,000 bits, about the same as int8 logistic regression | Table 3, Fig. 14 |
| E7 | Are differences statistically real? | McNemar tests and paired bootstrap: HDC vs LDA −4.8 points, p < 10⁻⁶ | Table 6 |
| E8 | Which classes fail first? | Sitting vs standing, clean and under faults | Figs. 13, 15 |
| E9 | Do random seeds change the story? | No: 5 projection seeds give 91.5-93.0% clean, p@5 0.071-0.101 | Table 15 |
| E10 | Why does int8 break LDA? | Large, canceling weights: rounding errors of 561 weights add up | §5.2.1 |
| E11 | Nearest mean in a high dimension? (instructor) | Raw features 84.5% → lifted at D = 10,000: 88.0% → D → ∞: 88.4%. Lifting closes a quarter to a third of the gap to LDA; retraining adds 3.6-4.7 points | Table 4, Fig. 10 |

**Outputs:** `results/extras/e1_*.csv` … `e11_*.csv`.

#### Steps 9-13: figures, tables, report, slides, archive

These never fit a model or read the test set; they only turn saved results into documents.

- **Script 05** draws every figure: `figures/F1`-`F13` for the report body, `FA1`-`FA3` for the appendix, `S1`-`S4`
  for slides.
- **Script 06** writes `report/generated/tables/*.tex` and `report/generated/numbers.tex`: about 1,350 LaTeX macros,
  one per number. **The report text never contains a typed-in result**; it uses macros like `\AccHdcFiveK` (= 91.5). That
  is why the team rule says: never change a number by hand.
- **latexmk** compiles `report/main.tex`.
- **Script 07** builds the 12 slides from the same figures and numbers, so slides and report cannot disagree.
- **Script 08** packs `submission/code.zip`.

### 3.3 How the report maps to the pipeline

| Report section | Produced by | Read this when you need |
|---|---|---|
| 1 Introduction | Text + macros from 06 | The problem and the six main findings |
| 2 Related Work | Text | What earlier HDC papers did and missed |
| 3 Problem Formulation | Text (equations) | The fault model, nearest mean as the Bayes rule, HDC as lifting |
| 4 Our Approach/Methodology | Text | HDC, baselines, storage formats, fault engine, scenarios, controls, test-set discipline |
| 5.1 Experimental Setup | Tables from 06 (T1, T2) | Data, hyperparameters, trials, metrics |
| 5.2 Results | Figures from 05, tables from 06 | Every finding above |
| 6 Conclusion | Text | The summary |
| 7 Task Allocation | Hand-written (Table 7) | Who did what: **the team must fill this in** |
| Appendix A-D | 05 and 06 | Full validation tables, extra figures, code availability, test-access log |

### 3.4 The one-sentence story

HDC gives up 3-5 points of clean accuracy and in return tolerates about 25 times more memory bit flips than the best
standard classifier. The main reason is that it stores one bit per value, not that its dimension is high. That
robustness protects the stored model, not noisy inputs.

---

## 4. Dividing the work among four people

There are two separate questions: **who owns which part of the project** (Table 7 in the report, nine work packages)
and **who does the remaining tasks before Dec. 15**.

### 4.1 Recommended split: one bundle per person, matched to the video

The slides already come in four speaker blocks (A-D). The simplest split gives each person the work packages behind
the slides they present. They then present, and answer questions on, what they own.

| Person | Video block | Work packages (Table 7) | What they must understand well | Report sections they proofread |
|---|---|---|---|---|
| **1** | **A**: slides 1-3 (title, motivation, research question) | **WP1** Data and splits; **WP8** Report (writing and editing, lead) | Why low-voltage memory flips bits; the float32 0.01 → 3.4 × 10³⁶ example; UCI HAR and the split by volunteer; related work | 1, 2, 3, 6 |
| **2** | **B**: slides 4-6 (HDC in one picture, data and protocol, fault model) | **WP2** HDC; **WP4** Fault engine | How HDC encodes, trains, retrains, predicts; nearest mean = Bayes rule; validation folds and the D\* rule; the XOR fault model, S1 vs S2 | 4.1-4.2, 4.5-4.8, 5.1 |
| **3** | **C**: slides 7-9 (main result, what makes HDC robust, theory) | **WP5** Main experiment; **WP6** Extras and theory | Reading Figure 3; p@5 and AUC; the controls table; MSB flips (E1, E2); the Gaussian √D model (E3); input corruption (E5) | 5.2.3-5.2.6, 5.2.9 |
| **4** | **D**: slides 10-12 (accuracy-memory trade-off, takeaways, closing) | **WP3** Baselines; **WP7** Figures and tables; **WP9** Presentation (slides, assembling and checking the video) | Each baseline and its int8 version; why int8 breaks LDA (E10); nearest mean in high D (E11); memory and speed (E6); limitations | 4.3-4.4, 5.2.1-5.2.2, 5.2.7-5.2.8, 5.2.10-5.2.11, appendix |

Notes for assigning names:
- E5 (input corruption) is recorded as Shubham's question, so Shubham fits naturally as Person 3, or as whoever
  presents slide 8.
- The team README names Tanay as the one who submits on Canvas and writes the AI-use statement. That works with any
  of the four bundles.
- Table 7 is a statement of who did what. Fill it with the split the team actually agrees reflects the work, and
  make sure each owner can explain their part in Q&A.
- Speaking time is roughly balanced: A about 1:45, B about 2:25, C about 2:40, D about 1:40. Person 1 and Person 4
  carry more of the writing and assembly work to compensate.

### 4.2 Remaining tasks before Dec. 15, 11:59 pm

| # | Task | Owner | By |
|---|---|---|---|
| 1 | Agree on the four bundles and fill the nine `\TODO{name}` cells in `report/sections/7_task_allocation.tex` | Team leader (Shubham), after a team call | Dec. 12 |
| 2 | Each person reads `06_PROJECT_WALKTHROUGH.md` and their report sections; lists typos or unclear points | Everyone | Dec. 13 |
| 3 | Each person rehearses their block from `04_speaker_notes_and_recording_guide.md` and checks their Q&A answers in `05_QA_prep.md` | Everyone | Dec. 13 |
| 4 | Record the four blocks in PowerPoint (Record > From Beginning; each person records their own slides) | Each person, their block | Dec. 14 |
| 5 | Assemble and export the MP4 (Export > Create a Video > Use Recorded Timings and Narrations); check length ≤ 10:00 and audio | Person 4 | Dec. 14 |
| 6 | Put the repository URL on the "Repository:" line in `report/sections/appendix.tex` | Person 1 | Dec. 13 |
| 7 | Write the AI-use statement (report, README "AI assistance", Q&A question 17) | Tanay | Dec. 14 |
| 8 | Rebuild the PDF on Overleaf (upload the report source, main file `main.tex`, pdfLaTeX) and check pages | Person 1 | Dec. 14 |
| 9 | Push the final README/report source to GitHub; **no pushes after the deadline** | Team leader | Dec. 15 before 11:59 pm |
| 10 | Submit once on Canvas: PDF + code archive + MP4 | Tanay | Dec. 15 before 11:59 pm |

### 4.3 Ground rules for everyone

- Never change a number, table, or figure by hand. The code writes them from saved results; if something looks wrong,
  tell the team.
- Keep the seven required section headings exactly as they are.
- No links to outside pages with results; everything graded is inside the PDF.
- Experiments go in a separate copy (`local_run/`), never in the folder that pushes to GitHub.
