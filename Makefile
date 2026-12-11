# One command reproduces everything after the data download: `make all`.
# All paths are relative (the project folder name contains '&', so never paste absolute paths unquoted).

PY := .venv/bin/python

.PHONY: setup data test tune debug final extras figures tables report slides zip all clean-latex

setup:            ## create the virtual environment (copies, for external drives) and install pinned packages
	python3.11 -m venv --copies .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:             ## download, unzip, and verify UCI HAR; dataset summary tables
	$(PY) scripts/00_download_data.py

test:             ## unit tests (bit flips, quantization, HDC identities, forward passes, splits, test-set guard)
	$(PY) -m pytest

tune:             ## validation-only model selection on 7 volunteer-wise folds (never reads the test set)
	$(PY) scripts/01_tune.py

debug:            ## dry run of the whole final stage on validation fold 0 (never reads the test set)
	$(PY) scripts/02_final_fit_and_clean_test.py --validation
	$(PY) scripts/03_fault_injection.py --validation --trials 3
	$(PY) scripts/04_extras.py --validation --trials 3

final:            ## final stage: refit, clean test metrics, main fault injection (S1, S2)
	$(PY) scripts/02_final_fit_and_clean_test.py --final
	$(PY) scripts/03_fault_injection.py --final

extras:           ## final stage: extra experiments E1-E11
	$(PY) scripts/04_extras.py --final

figures:          ## all figures from saved results (PDF for the report, 300-dpi PNG for the slides)
	$(PY) scripts/05_figures.py

tables:           ## LaTeX tables and report/generated/numbers.tex from saved results
	$(PY) scripts/06_tables_and_numbers.py

report: tables figures   ## compile the report and copy it to submission/
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp report/main.pdf submission/EECE5644_Final_Project_Report.pdf

slides:           ## the slide deck (python-pptx)
	$(PY) scripts/07_build_slides.py

zip:              ## submission/code.zip (code, tests, configs, report source, result CSVs; no data, no venv)
	$(PY) scripts/08_make_submission.py

all: data test tune final extras figures tables report slides zip

clean-latex:
	cd report && latexmk -C main.tex
