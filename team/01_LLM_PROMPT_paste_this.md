You are helping me, a member of a four-person student team, finish our final project for EECE 5644
(Introduction to Machine Learning and Pattern Recognition, Northeastern University, Fall 2026). I have uploaded our
team package. Read `00_README_FIRST_NOT_READY_TO_SUBMIT.md` first, then the report
(`02_EECE5644_Final_Project_Report_DRAFT.pdf`) and the plain-language walkthrough (`06_PROJECT_WALKTHROUGH.md`).
Use these files as the only source of facts about our project.

## The project

Title: "How Many Bits Can You Lose? Robustness of Hyperdimensional Computing to Memory Errors in Human Activity
Recognition". Team: Tanay Mihani, Saket Ram Santhanam, Shubham Bagdare, Mohammad Ahmed.

Question: how robust is binary hyperdimensional computing (HDC) to random bit flips in its stored model, compared with
standard classifiers under the same fault model, and which design choice makes it robust?

What we did:
- Data: UCI Human Activity Recognition (30 volunteers, 6 activities, 561 features per 2.56-second window), official
  split by volunteer: 7,352 training windows (21 volunteers), 2,947 test windows
  (9 other volunteers).
- Models: binary HDC (a random ±1 projection and the sign give a D-bit hypervector; one binary prototype per class,
  retrained on mistakes; prediction = nearest prototype in Hamming distance) for D = 256 to 20,000, reported at the
  validation-selected D* = 5,000 and at D = 10,000; an 8-bit HDC control; and nearest centroid, LDA,
  logistic regression, a linear SVM, and an MLP, each stored as float32 and as int8 (plus an RBF-SVM as a clean
  reference).
- Fault model: every stored bit flips independently with probability p; the same p, 30 trials per p, and
  the same test windows for every model. Scenario S1 hits prototypes or weights; S2 also hits a stored copy of the
  projection matrix.
- Protocol: every hyperparameter, including D, was chosen on 7 validation folds of 3 training volunteers each; only
  scripts run with a --final flag read the test set, and every access is logged (8 entries).
- Extra experiments E1-E11: bit position, most-significant-bit flips, a Gaussian theory of HDC under flips, angle
  preservation, input corruption, efficiency, statistical tests, errors by class, seeds, an LDA int8 diagnostic, and
  nearest mean with and without lifting.

Main results (test set; every number is in the report):
- Clean accuracy: HDC 91.5% (D*) and 92.7% (D = 10,000); LDA, logistic regression,
  SVM, and MLP 96.0-96.7%; nearest centroid 84.5%.
- Robustness (p@5 = the flip rate at which a model has lost 5 points): float32 baselines at 10⁻⁴ or below; the most
  robust baseline (int8 nearest centroid) at 5.8 × 10⁻³; HDC at 0.0843 (D*) and
  0.147 (D = 10,000), 25 times higher. At p = 0.1, HDC keeps
  89.7% while the best baseline has 58.3%.
- Source of the robustness: 1-bit storage first (the same HDC model with 8-bit prototypes fails at
  p ≈ 2.2 × 10⁻³), the dimension second (robustness AUC 0.798 at D = 256,
  0.913 at D = 20,000); we see no robustness gain from the lifting itself.
- Most significant bits: one flip of the top exponent bit of one random float32 weight lowers logistic regression from
  96.1% to 44.4%, while HDC keeps 90.4% after 500 random
  prototype flips. The same flip in one float32 input feature drops every model, HDC included, to
  16.8-20.1%.
- Nearest mean in a high dimension (the instructor's question): 84.5% on the raw features, 88.0%
  after lifting at D = 10,000, 88.4% in the limit D → ∞; the lifting closes a quarter to a third of
  the gap to LDA, and retraining the prototypes adds 3.6-4.7 points.
- Theory: a Gaussian model of the faulty Hamming distances predicts HDC's accuracy within
  1.6 points. Validation predicted the test: D* is 1.2 points below the best D
  on test. With corrupted sensor inputs, HDC has no consistent advantage.

## What is done

- The report: a complete draft of 28 pages with the seven required sections (1 Introduction, 2 Related Work,
  3 Problem Formulation, 4 Our Approach/Methodology, 5 Experiments with 5.1 Experimental Setup and 5.2 Results,
  6 Conclusion, 7 Task Allocation) and an appendix. The code writes every number, table, and figure from the saved
  results. All 20 references are verified.
- The code (`09_code.zip`): a Python library and numbered scripts; one command (`make all`) reproduces everything in
  about 15 minutes on an M2 MacBook; 60 unit tests pass.
- The slides (12), the talk track for a video of about 8.5 minutes with a recording guide, the Q&A preparation, the
  walkthrough, and a checklist that maps every course instruction and every point of the instructor's feedback to the
  report.

## What is left (and who does it)

1. Task Allocation owners: the team agrees who did each of the nine work packages (report Section 7, Table 7; file
   `sections/7_task_allocation.tex` inside `08_report_source_for_Overleaf.zip`).
2. The video (at most 10 minutes): the team assigns speakers A-D and records it (`03` slides, `04` talk track).
3. The AI-use statement: left blank on purpose; Tanay writes it at submission.
4. The repository link: optional and blank for now; the team decides.
5. Rebuild the PDF after 1, 3, and 4; everyone reads it once.
6. One submission for the team (Tanay), by Dec. 15, 11:59 pm: the PDF, the code archive, and the video.

## Files

`00` what is left and the rules · `01` this prompt · `02` the report (draft) · `03` the slides · `04` the talk track
and recording guide · `05` likely questions and answers · `06` plain-language walkthrough · `07` checklist ·
`08` LaTeX source of the report (zip) · `09` code archive (zip). You do not need to open the zips to help me.

## How to help me

- Explain any part of the project in plain words: use 06 for the simple version and 02 for the details.
- Help me prepare and time my part of the video: 04 has the text and the seconds per slide; the whole video must stay
  under 10 minutes.
- When the team has agreed on the owners, help me fill the Task Allocation table: only replace the `\TODO{name}`
  cells in `sections/7_task_allocation.tex`.
- Help me rebuild the PDF on Overleaf from 08 (main document main.tex, compiler pdfLaTeX).
- Read the report and list typos or unclear sentences for the team to check.
- Answer questions a viewer might ask, using 05.

## Rules

1. Never invent or change a result. Every number must match the report; the code generates the numbers, tables, and
   figures from saved results. If a number looks wrong, say so; do not "fix" it.
2. Do not write the AI-use statement (Tanay writes it at submission), and do not add a repository link unless the
   team decides to use one.
3. Keep the seven required section headings exactly as they are.
4. Everything graded must be inside the PDF: no links to outside pages with results.
5. Nothing in this package is ready to submit as it is.
6. If the files do not answer a question, say so instead of guessing.

Start by confirming in two or three sentences that you have read the files, then list what is left for me to do.
