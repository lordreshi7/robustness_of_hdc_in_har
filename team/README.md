# Team folder (temporary, remove before submission)

Everything the four of us need to finish the project. This folder is **not** part of the code submission: once
everyone has finished their part, delete `team/` in one commit before the deadline, so that the repository the
report links to holds only the code. **No pushes after Dec. 15, 11:59 pm.**

Get it: `git clone https://github.com/lordreshi7/robustness_of_hdc_in_har` (or `git pull` if you already have it).

## What is here

| File | What it is | Start here if you want to |
|---|---|---|
| `PROJECT_GUIDE.md` | How to run the code on Windows, what each step does, how to read every result, **the proposed work split**, and the day-by-day task list | Know your part and the plan |
| `00_README_FIRST_NOT_READY_TO_SUBMIT.md` | Tanay's status note: what is done, what is left, ground rules | See the original hand-off |
| `01_LLM_PROMPT_paste_this.md` | A prompt to paste into your AI assistant together with these files | Get help from an assistant |
| `02_EECE5644_Final_Project_Report_DRAFT.pdf` | The report draft (28 pages). Table 7 is on page 18 | Read the report |
| `03_EECE5644_Final_Presentation.pptx` | The 12 slides for the video | Record your block |
| `04_speaker_notes_and_recording_guide.md` | What to say on each slide (blocks A-D) and how to record | Rehearse |
| `05_QA_prep.md` | 17 likely questions with answers | Prepare for questions |
| `06_PROJECT_WALKTHROUGH.md` | Plain-language tour of every result | Understand the project quickly |
| `07_FINAL_CHECKLIST.md` | Every course instruction and every point of the instructor's feedback, and where the report meets it | Check the report against the rules |
| `08_report_source_for_Overleaf.zip` | LaTeX source of the report, ready to upload to Overleaf | Rebuild the PDF |

The code archive (`09_code.zip` in the original package) is the rest of this repository.

## Where the editable report files are

The master copy of the report source is `report/` at the top of this repository. The three places still to fill:

| What | File | Who |
|---|---|---|
| Owner names (Table 7, nine `\TODO{name}` cells) | `report/sections/7_task_allocation.tex` | Team leader, after the team agrees |
| Repository line | `report/sections/appendix.tex`, line "Repository:" | Person 1 |
| AI-use statement | `report/sections/appendix.tex` (section "AI use"), `README.md` ("AI assistance"), `team/05_QA_prep.md` (question 17) | Tanay |

Edit them in the repository and push. Whoever rebuilds the PDF on Overleaf uploads `08_report_source_for_Overleaf.zip`
once, then copies in the two edited files (`sections/7_task_allocation.tex` and `sections/appendix.tex`) from the
repository before recompiling (main document `main.tex`, compiler pdfLaTeX). The zip is a snapshot of Dec. 8; do not
edit anything else in it.

## Rules

- Never change a number, table, or figure by hand: the code writes them from `results/`.
- Do not run scripts 00, 02, 03 or 04 inside your clone of this repository: they append to
  `results/TEST_ACCESS_LOG.txt` and can change the saved numbers. Experiment in a separate copy (see `PROJECT_GUIDE.md`).
- Pull before you edit, push soon after, and tell the team in the chat what you changed.
