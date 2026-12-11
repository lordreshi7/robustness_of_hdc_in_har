# Project walkthrough: How Many Bits Can You Lose?

This is the whole project in plain language, so that each of us can explain any part of it in the talk or in Q&A.
Numbers are from the final run (`results/`); the report (`submission/EECE5644_Final_Project_Report.pdf`) has the exact
values with confidence intervals.

## 1. The idea

Small devices can save energy by running their memory at a lower voltage. The catch: stored bits then flip at random
(a 0 becomes 1 or a 1 becomes 0), and nothing warns you. The model just computes with wrong numbers. In a 32-bit float,
one flip of the top exponent bit turns 0.01 into about 3.4 × 10^36.

Hyperdimensional computing (HDC) stores each class as a long vector of bits and is said to tolerate such errors. We
tested that claim fairly: the same fault model, the same test windows, and the same number of trials for HDC and for
five standard classifiers. We then asked *why* HDC is robust, with controls that change one design factor at a time.

## 2. The data

UCI Human Activity Recognition (HAR): 30 volunteers wore a phone on the waist and did six activities (walking,
walking upstairs, walking downstairs, sitting, standing, lying). The phone's accelerometer and gyroscope were cut into
windows of 2.56 s, and each window has 561 engineered features already scaled to [-1, 1].

- Official split by volunteer: 7,352 training windows (21 people) and 2,947 test windows (9 other people).
- Windows overlap by 50% and come from the same people, so we **never split by window**. For tuning we cut the 21
  training volunteers into 7 folds of 3 people.
- `features.txt` has 84 repeated names, so the code uses column positions.

## 3. The models

- **Binary HDC (our main model).** Center the 561 features, multiply by a fixed random ±1 matrix P (D × 561), and keep
  the signs: that gives a hypervector of D bits. Training adds the hypervectors of each class and keeps the signs, so
  each class has one binary *prototype*. Retraining fixes the sums after mistakes (20 or 10 epochs, chosen on
  validation). A new window gets the class of the nearest prototype in Hamming distance. Only the 6 prototypes
  (6·D bits) are stored; the matrix P can be rebuilt by hardware from a seed.
- **The course connection.** Nearest class mean is the Bayes rule for Gaussian classes with equal priors and a shared
  covariance σ²I. For ±1 vectors, squared distance = 4 × Hamming distance, so single-pass HDC is the same nearest-mean
  rule after a random "lifting" to D dimensions; retraining then tunes the prototypes like a perceptron. The sign
  lifting approximates an angular (arc-cosine) kernel.
- **8-bit HDC (control).** The same model and the same class sums, but the prototypes are stored as 8-bit integers and
  compared by cosine similarity. It isolates the effect of 1-bit storage.
- **Nearest centroid (NC).** The nearest-mean rule on the raw features: the "no lifting" control.
- **LDA.** Gaussian classes with a shared full covariance (with shrinkage; without shrinkage it fails, see §7).
- **Logistic regression (LR), linear SVM, MLP** (one hidden layer of 128 ReLU units). Standard classifiers.
- **RBF-SVM.** Clean-accuracy reference only (96.2%, matching the 96% of the dataset paper).

## 4. How the models are stored, and the fault model

- **float32**: 32 bits per value. **int8**: 8 bits per value with one scale per tensor (we checked: quantization costs
  ≤ 0.2 points, except LDA). **1-bit**: HDC prototypes.
- **Protected (never faulted)**: the int8 scales, the HDC centering vector, the class count, the code.
- **Fault model**: every stored bit flips independently with probability p (b' = b XOR e). We test
  p = 0, 10^-5, 10^-4, 10^-3, 10^-2, 0.05, 0.1, 0.2, 0.3, 0.4, with 30 random trials each. Bigger models get more flips
  at the same p, as they would in the same faulty memory.
- **Scenario S1** (main): faults in the prototypes or the weights. **Scenario S2**: also in a stored 1-bit copy of P.
- If a flipped exponent creates NaN or infinity in a window's scores, that window counts as wrong (the appendix shows
  that a lenient rule changes nothing important).

## 5. How we chose settings without touching the test set

Every hyperparameter (D, epochs, C, MLP size, LDA shrinkage) was chosen by mean validation accuracy on the 7 volunteer
folds. For D we fixed a rule in advance: the smallest D within 0.5 points of the best. That gave **D\* = 5,000**; we
also report D = 10,000 (our proposal's setting). The test loader refuses to run without `final=True` and logs every
access: `results/TEST_ACCESS_LOG.txt` has 8 lines (a file check after download, the three final-stage scripts, their
complete re-run after a bug fix, and one run of two analyses added on 8 Dec after checking the instructor's feedback:
E11 and float32 input flips in E5; nothing was chosen from them). Validation predicted the test well: D\* is 1.2 points
below the best D on test, and LDA (best on validation) is 0.4 points below the best baseline on test (Table 10).
Before the final stage we ran the whole fault pipeline on a validation fold (`make debug`) to catch bugs.

## 6. What each experiment showed

| Experiment | Question | Answer (key numbers) | Figure / table |
|---|---|---|---|
| Clean test | How accurate is each model? | HDC 91.5% (D\*), 92.7% (D = 10,000); LR 96.1%, SVM 96.7%, MLP 96.0%, LDA 96.3%, NC 84.5% | Table 3 |
| Lifting | What does the lifting add? | HDC without retraining 87.2% vs NC 84.5% (+2.6 points; significant per window, but the per-volunteer interval includes 0) | Table 6 |
| Main result (S1) | How much damage can each model take? | float32 baselines lose 5 points by p ≤ 10^-4 (MLP below 10^-5); int8 baselines by p ≤ 6 × 10^-3; HDC at p ≈ 0.084 (D\*) and 0.147 (D = 10,000). At p = 0.1: HDC 89.7%, best baseline 58.3% | Fig. 3, Table 5 |
| 1-bit vs 8-bit HDC | Is it the storage format? | Yes. 8-bit HDC fails at p ≈ 2.2 × 10^-3, like the int8 baselines | Fig. 5a |
| Dimension | Is it the dimension? | Partly: robustness AUC 0.798 (D = 256) to 0.913 (D = 20,000) | Fig. 4 |
| Averaged prototype | Do class means help? | Among int8 models, NC is the most robust (AUC 0.722 vs ≤ 0.635) | Fig. 5b |
| Lifting at 8 bits | Does lifting alone add robustness? | We see no gain: 8-bit HDC (AUC 0.710) ≈ int8 NC (0.722), and NC has the higher p@5. No pair isolates the lifting perfectly (8-bit HDC is also retrained and uses cosine) | Table 11 (appendix) |
| Retraining | Does retraining help robustness? | It adds 4.3 points of accuracy and a higher AUC, but the single-pass model is better at high p (p@5 0.244 vs 0.084): retraining shrinks the margins | Fig. 5d |
| S2 | What if P is stored in faulty memory too? | Some loss (AUC 0.908 → 0.879 at D = 10,000), still far ahead of every baseline | Fig. 5c |
| E1 bit position | Which bits matter? | float32: the top exponent bit (bit 30) destroys LR, SVM, MLP, NC; LDA breaks even from mantissa bit 17. int8: bit 7. HDC: every bit counts the same | Fig. 6 |
| E2 MSB flips | Does one MSB flip break a model? (instructor's question) | One bit-30 flip: LR 96.1% → 44.4%, SVM → 49.4%. 500 random HDC flips: 90.4% | Fig. 7 |
| E3 theory | Can we predict HDC's curve? | A Gaussian model of the flipped Hamming distances is within 1.6 points everywhere; robustness grows like √D | Fig. 8 |
| E4 angles | Does the encoding preserve angles? | Hamming/D ≈ θ/π; error 0.033 at D = 256, 0.0045 at D = 10,000 (as theory says) | Fig. 11 (appendix) |
| E5 input corruption | What about noisy sensors? (Shubham's question) | No consistent advantage: under Gaussian noise HDC loses a bit less than LR and the MLP, but with 40% of features zeroed HDC keeps 47% vs LR 83%, MLP 85% | Fig. 9a-c |
| E5(d) float32 input flips | Does an MSB flip in an *input* feature destroy the models? (instructor's remark, second reading) | Yes, every model, HDC included: one bit-30 flip in one float32 feature per window leaves 16.8-17.7% (baselines) and 19.8-20.1% (HDC), near a constant guess. The flipped feature is multiplied by 2^128 and dominates every score. In int8 the damage is bounded: one flipped feature costs at most 0.7 points | Fig. 9d |
| E6 efficiency | Memory and speed? | HDC D\* stores 30,000 bits ≈ int8 LR (26,976); 19.8 µs per window in our NumPy code vs 0.1 µs for LR | Table 3, Fig. 14 |
| E7 tests | Are the differences real? | HDC vs LDA: -4.8 points, McNemar p < 10^-6; 8-bit vs 1-bit HDC on clean data: no difference (p = 0.52) | Table 6 |
| E8 classes | Which classes fail first? | Sitting vs standing, clean and under faults (as the proposal predicted) | Fig. 13, 15 |
| E9 seeds | Do seeds change the story? | No. HDC D\* over 5 projection seeds: 91.5-93.0% clean, p@5 0.071-0.101 | Table 15 |
| E10 LDA int8 | Why does int8 break LDA? | Large, canceling weights: one int8 step is 13.7, and the rounding errors of 561 weights add up in every score; rounding only the weights lowers training accuracy from 98.2% to 57.5% | Section 5.2.1 |
| E11 nearest mean | How does nearest mean in a high dimension compare with other methods? (instructor's question) | Raw features 84.5%; lifted with real-valued means 85.4% (D = 256) to 88.0% (D = 10,000); D → ∞ (arc-cosine kernel) 88.4%; that closes a quarter to a third of the gap to LDA (26% validation, 33% test) (96.3%). Retraining on the same lifted vectors adds 3.6-4.7 points. Validation shows the same pattern | Table 4, Fig. 10 (appendix) |

## 7. Surprises and honest negatives (good Q&A material)

- **LDA without shrinkage gives 17% (chance).** The 561 features are nearly collinear, so the pooled covariance is
  singular. With automatic shrinkage LDA is the best baseline (94.4% validation, 96.3% test).
- **LDA in int8 falls to 56.4%.** Its weights are large (|w| up to 1,735), so one int8 step is about 14; the rounding
  errors of 561 weights add up in every score and reorder the classes. Rounding only the weights drops training
  accuracy to 57.5%; rounding only the intercepts keeps 92.2%. The other models lose ≤ 0.2 points.
- **Lifting improves accuracy; we see no robustness gain from it.** The robustness comes from 1-bit storage (plus
  dimension). The lifting accuracy gain (+2.6 points) is significant over windows but not over volunteers.
- **Retraining makes HDC more accurate but less robust at high flip rates** (it shrinks the margins, and small
  margins flip first).
- **At p = 10^-3, the int8 MLP is still more accurate than HDC**; HDC wins from p = 0.01 upward.
- **HDC has no consistent advantage with noisy inputs.** Memory faults and sensor noise are different problems.
- **A bug found by review.** An independent check found that the bootstrap interval of p@5 dropped resamples below the
  smallest tested p. We fixed it and re-ran the whole final stage; every trial result came out identical, and only those
  intervals changed (the test-access log shows the re-run).

## 8. Where everything lives

- Code: `src/hdfault/` (library), `scripts/00`-`08` (pipeline), `tests/` (60 tests), `configs/default.yaml`.
- Raw numbers: `results/tuning/` (validation), `results/final/clean_test.csv`, `results/faults/s1_*.csv` and
  `s2_*.csv` (every trial and the summaries), `results/extras/` (E1-E11), `results/TEST_ACCESS_LOG.txt`.
- Figures: `figures/F1`-`F13` (report), `FA1`-`FA3` (appendix), `S1`-`S4` (slide versions). PDF for the report, PNG for
  slides.
- Report: `report/main.tex` and `report/sections/`; every number is a macro in `report/generated/numbers.tex`.
- Slides: `slides/EECE5644_Final_Presentation.pptx`, `slides/speaker_notes.md`, `slides/QA_prep.md`.
- Submission: `submission/EECE5644_Final_Project_Report.pdf`, `submission/code.zip`.
- Rerun everything: `make all` (about 15 minutes); see `README.md`.

## 9. Words we use

- **p**: the probability that one stored bit flips. **D**: the number of bits in a hypervector.
- **p@5**: the largest tested p at which the model is still within 5 points of its clean accuracy (we also interpolate).
- **Robustness AUC**: the average accuracy over p from 10^-4 to 0.4 on a log scale (1.0 = perfect at every p).
- **S1 / S2**: faults in the prototypes or weights only / also in a stored projection matrix.
- **D\***: the dimension chosen on validation (5,000).
