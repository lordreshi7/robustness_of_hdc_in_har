# EECE 5644 final project: team package (NOT READY TO SUBMIT)

**Do not submit anything from this package yet.** The report still has red `[TODO: name]` cells in the Task
Allocation table, an empty "AI use" section, and a blank repository line, and the video has not been recorded. When
the steps below are done, Tanay makes the one submission for the team.

**Deadline: Dec. 15, 11:59 pm (Canvas).** One submission per team: (a) the report PDF, (b) the code, (c) a video of
the presentation, at most 10 minutes long.

## What is in this package

| File | What it is | Status |
|---|---|---|
| `00_README_FIRST_NOT_READY_TO_SUBMIT.md` | This file | |
| `01_LLM_PROMPT_paste_this.md` | Prompt for your AI assistant: upload the files of this package, then paste this text | |
| `02_EECE5644_Final_Project_Report_DRAFT.pdf` | The report: 28 pages, the seven required sections, appendix | Draft: owner names, AI use, repository line missing |
| `03_EECE5644_Final_Presentation.pptx` | 12 slides for the video | Ready to record |
| `04_speaker_notes_and_recording_guide.md` | What to say on each slide (about 8.5 minutes, four speaker blocks A-D) and how to record | Ready |
| `05_QA_prep.md` | 17 likely questions with short answers | Reference; question 17 left blank |
| `06_PROJECT_WALKTHROUGH.md` | Plain-language tour of the project and of every result | Reference |
| `07_FINAL_CHECKLIST.md` | Every course instruction and every point of the instructor's feedback, the reason behind it, and where the report meets it | Reference |
| `08_report_source_for_Overleaf.zip` | LaTeX source of the report; compiles on its own (Overleaf or local LaTeX) | Fill the owner names here |
| `09_code.zip` | The code to submit: pipeline, 60 unit tests, saved results, figures | Ready, except the "AI assistance" section of its README |

Paths in 06 and 07 (for example `report/sections/7_task_allocation.tex` or `make report zip`) refer to the project
folder on Tanay's machine. In this package the report source is inside 08 and the code inside 09.

## What is done

- **The study.** On the UCI HAR data (7,352 training and 2,947 test windows, split by volunteer), we
  compared binary hyperdimensional computing (HDC) with nearest centroid, LDA, logistic regression, a linear SVM, and
  an MLP, each stored as float32 and int8, under one fault model: every stored bit flips with probability p
  (30 trials per p). Every choice was made on volunteer-wise validation folds; the test set was read only
  in the final stage, and every access is logged.
- **Main result.** HDC keeps its accuracy up to a flip rate 25 times higher than the most
  robust baseline, but is 3.2-5.2 points less accurate on clean data. 1-bit storage is
  the main source of the robustness.
- **The instructor's feedback** is answered point by point (07 lists where), including his nearest-mean question and
  his remark about flipping the most significant bit.
- **Deliverables:** the report (complete except the items below), the code (60 unit tests pass; one command
  reproduces everything), the slides, speaker notes with a recording guide, Q&A preparation, walkthrough, checklist.

## What is left

| # | Task | Who | Where |
|---|---|---|---|
| 1 | Agree who did each of the nine work packages and fill in the owners | Whole team | Report Section 7, Table 7: file `sections/7_task_allocation.tex` in 08, or send the names to Tanay |
| 2 | Assign speakers A-D, record the video (at most 10:00), export it as MP4 | Whole team | 03 and 04 (recording guide at the top of 04) |
| 3 | AI-use statement | Tanay, at submission | Report: last section "AI use"; code: "AI assistance" in README.md inside 09; question 17 in 05 |
| 4 | Repository link (optional; the course accepts the code archive alone) | Team decides; blank for now | Report Appendix C, line "Repository:" in `sections/appendix.tex`. If used: code only, push before the deadline, do not edit after it |
| 5 | Rebuild the PDF after steps 1, 3, and 4 | Tanay (`make report zip`) or anyone (Overleaf: upload 08, Recompile) | 08 |
| 6 | Read the whole PDF once | Everyone | 02 |
| 7 | Submit once: PDF, code archive, video | Tanay | Canvas |

## Ground rules while finishing

- Do not change any number, table, or figure by hand. The code writes them from the saved results; if something looks
  wrong, tell Tanay.
- Keep the section headings (the course requires them) and keep every result inside the PDF: no links to outside
  pages with results.
- Leave the AI-use places blank; Tanay fills them at submission.

## Using your AI assistant

Upload every file of this package to your assistant (if it cannot open .zip files, skip 08 and 09; the rest is
enough), then paste the whole text of `01_LLM_PROMPT_paste_this.md` as your first message.
