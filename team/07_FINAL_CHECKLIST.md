# Final checklist

Page numbers refer to `submission/EECE5644_Final_Project_Report.pdf` (28 pages: body on pp. 1-18, ending with the
task table at the top of p. 18; references on pp. 18-19; appendix on pp. 20-28). Updated 2026-12-08 after checking every instructor instruction against its reason.

## 0. What to submit (course notice: due Dec. 15, 11:59 pm; one submission per team)

| Item | File | Status |
|---|---|---|
| (a) Project report, one PDF | `submission/EECE5644_Final_Project_Report.pdf` | Ready. The team fills the task-allocation names and the AI-use statement, and optionally the GitHub link (section 4) |
| (b) Code used for the experiments | `submission/code.zip`; optionally a repository link in Appendix C | Ready |
| (c) Video of the presentation, at most 10 minutes | record from `slides/EECE5644_Final_Presentation.pptx` with `slides/speaker_notes.md` | Team records it. The notes run about 8.5 minutes (1,114 spoken words); a recording guide is at the top of the notes |

## 1. Course instructions: the reason behind each, and where it is met

| Instruction | Why it is asked (our reading) | Evidence |
|---|---|---|
| Analyze a dataset and/or solve an ML problem *demonstrating the principles learned in class* | The project is graded on course principles, not only on results | UCI HAR (§1, p. 1). Bayes nearest-mean rule (Eq. 4), LDA, LR, SVM, MLP, lifting and kernels (Eqs. 5-7), cross-validation grouped by volunteer, Gaussian approximation, hypothesis tests (§3, pp. 3-4; §4.8, p. 6). The instructor's nearest-mean question is answered with these tools in §5.2.2 (pp. 9-10) |
| One PDF with all math, numerical, and visual results; only the PDF is graded | Graders read the PDF only | Equations in §3; 9 figures and 7 tables in the body, 7 figures and 9 tables in the appendix. The new analyses (E11, float32 input flips, validation against test) are all inside the PDF |
| Do not link from the PDF to outside documents with results | Material outside the PDF is not graded and could change after the deadline | Checked: the PDF text contains no URL. The repository line in Appendix C (p. 27) is blank on purpose; if filled, it points to code only |
| Code as a file and/or a repository link; do not edit the repository after the deadline | A later timestamp could look like a late submission | `submission/code.zip`. If the team adds a GitHub link: push before the deadline and do not touch the repository after it |
| Sections 1-7 with easily identifiable headings; 5 has "Experimental Setup" and "Results" | Graders find each part quickly | §1 p. 1, §2 p. 2, §3 p. 3, §4 p. 4, §5 p. 7 (5.1 p. 7, 5.2 p. 8), §6 p. 17, §7 p. 17, with the exact headings |
| Introduction: problem, motivation, and a quick statement of the main findings | The reader sees the answer first | pp. 1-2: problem and motivation, then six "Main findings" bullets, now including the nearest-mean answer and the float32 input result |
| Experimental Setup: how the experiments were set up and which metrics | Results can only be judged with the protocol | §5.1 (p. 7): data, hyperparameters, fault trials, metrics and intervals, hardware; §4.5-4.7 (p. 6): fault engine, scenarios and controls, model selection and the test stage |
| Results: tables or figures, and an explanation of the main findings | Numbers need interpretation | §5.2 (pp. 8-17); every figure and table is referenced and discussed in the text |
| Conclusion, possibly future work | Summary | §6 (p. 17) |
| Task Allocation | The split of work must be visible | §7 (p. 17), Table 7 (p. 18); owners are red TODOs for the team |
| Presentation (now a recorded video of at most 10 minutes) | Course notice of Dec. 15 | 12 slides; notes timed to about 8.5 minutes; slide 12 is a closing slide (no live questions) |

## 2. The instructor's proposal feedback: the reason behind each point, and where it is met

| Feedback | Why he asked (our reading) | Evidence |
|---|---|---|
| HDC is an extreme form of lifting followed by a nearest-class-mean rule, the Bayes classifier for Gaussian classes | Tie the project to the course framework | §3 "Nearest mean is the Bayes rule", "HDC as lifting", "Nearest mean after lifting, and its limit" (Eqs. 4-7, pp. 3-4); §4.8 (p. 6) |
| Quantify how the simple nearest-mean classifier in a high dimension performs compared with other methods | Is lifting plus nearest mean competitive? | New E11, §5.2.2 (pp. 9-10) with Table 4 (p. 9), plotted in Appendix Figure 10 (p. 21), on validation and test: 84.5% on raw features, 88.0% after lifting at D = 10,000, 88.4% as D → ∞ (arc-cosine kernel), against 96.0-96.7% for LDA, LR, SVM, and MLP; HDC with retraining 91.5-92.7%. The lifting closes a quarter to a third of the gap (26% on validation, 33% on test); a larger D cannot close the rest. Also in the introduction, the conclusion, slide 10, and Q&A 9 |
| Use a validation set to choose D; measure the test set only at the end | A test score used for choices is optimistic | §4.7 (p. 6), Table 2 (p. 7), Fig. 2 (p. 8). New "Validation against test" paragraph (p. 9) and Table 10 (p. 21): D* is 1.2 points below the best D on test, and LDA (best on validation) is 0.4 points below the best baseline on test. Test-access log: Table 16 (p. 28), explained in Appendix D (p. 27) |
| Explore the robustness of other methods (logistic etc.) to bit flips | A fair comparison | Main comparison at float32 and int8: Fig. 3 (p. 10), Table 5 (p. 11) |
| Flipping the most significant bit of a feature would destroy off-the-shelf methods; probably known in the literature | Check the expectation and cite the known work | Stored values: §5.2.5 (from p. 13), Figs. 6-7 (pp. 13-14), citations [2, 3, 16]. Input features: new float32 input flips, Fig. 9d and §5.2.9 (pp. 15-16): every model, HDC included, falls to 16.8-20.1% after one flipped feature per window; int8 inputs keep the damage bounded. The end of §5.2.5 (p. 14) answers both readings of "feature" |
| Split tasks across team members and report the split | Every member's part must be visible | §7 (p. 17), Table 7 (p. 18) |

## 3. Final QA

- [x] Seven sections with the exact headings, plus 5.1 Experimental Setup and 5.2 Results.
- [x] All math, numbers, and figures are inside the PDF; the PDF contains no URL.
- [x] Every number in the report comes from `results/`: `scripts/06_tables_and_numbers.py` writes 1,352 macros (the
      text uses 238 of them) and the 15 data tables (Table 7, the task split, is written by hand). Literal numbers left in the text are design settings, dataset facts,
      cited facts, or exact arithmetic (for example $2^{128}$).
- [x] Test set read only by `--final` scripts; `results/TEST_ACCESS_LOG.txt` has 8 entries: a one-time integrity check
      (no model), the three final-stage scripts after every choice was fixed, their complete re-run after an
      independent review found a bug in the p@5 bootstrap interval (every trial reproduced exactly), and one run on
      2026-12-08 that added E11 and the float32 input flips after the check against the instructor's feedback (E11 ran
      on the validation folds first; no choice depends on either; the other E5 results reproduced exactly).
- [x] Validation split by volunteer (7 folds of 3); D* = 5,000 by the pre-registered 0.5-pp rule; validation against
      test reported (Table 10).
- [x] Baselines at float32 and int8; scenarios S1 and S2; all controls; p@5, AUC, and accuracy at three p values,
      with confidence intervals.
- [x] Lifting and Bayes view explained and measured (E11); MSB results shown for stored values and for inputs, and
      cited.
- [x] All 20 references come from the verified `references.bib`, and all 20 are cited; the ScaleHD title keeps the
      published spelling "Adapative".
- [x] The report compiles with no errors, no undefined references, and no overfull boxes; new figures checked at
      print size.
- [x] 60 unit tests pass.
- [x] Slides (12, format validated, no text overflow), speaker notes with a recording guide, Q&A preparation (17
      questions), walkthrough, this checklist, and `code.zip` are rebuilt.
- [x] `make all` reproduces the pipeline (see README); the default tuning run includes the nearest-mean analysis.
- [x] `PROGRESS.md` records this session.

## 4. Team to-do

1. **Task Allocation names.** Replace the nine red `\TODO{name}` cells in `report/sections/7_task_allocation.tex`
   with the owners of each work package, then run `make report zip`.
2. **Repository link (optional).** Appendix C has a blank space after "Repository:" in
   `report/sections/appendix.tex`. The course accepts `code.zip` alone. If the team uses GitHub, put the URL there,
   push before the deadline, and do not edit the repository after it; otherwise delete that line. Then run
   `make report zip`.
3. **AI-use statement.** Left blank on purpose, to be written at submission following the course instructions, in
   three places: the "AI use" section at the end of the report (`report/sections/appendix.tex`), the
   "AI assistance" section of `README.md`, and question 17 in `slides/QA_prep.md` (generated by
   `scripts/07_build_slides.py`, so edit the script, then run `make slides`).
4. **Read the whole PDF once** (about 30 minutes), in particular §5.2 and the limitations.
5. **Record the video** (at most 10 minutes): assign the four speaker blocks in `slides/speaker_notes.md`, record,
   export to MP4, and check the length and the audio.
6. **Submit once by Dec. 15, 11:59 pm:** one person uploads the PDF, the code, and the video.
