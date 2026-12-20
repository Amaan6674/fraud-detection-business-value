PY := .venv/bin/python
export PYTHONWARNINGS := ignore::FutureWarning

.PHONY: setup test train analyse experiments report pdf all

setup:        ## create .venv and install the pinned dependencies and the package
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .

test:         ## unit tests (no dataset needed)
	$(PY) -m pytest -q

train: test   ## train 3 models x 4 folds -> results/predictions.npz (~9 min)
	$(PY) scripts/01_train_models.py

analyse:      ## base cost analysis and Figure 1 -> results/
	$(PY) scripts/02_analyse_costs.py

experiments:  ## calibration, bootstrap, resampling, scenarios, capacity, bands -> results/experiments/
	$(PY) scripts/03_run_experiments.py

report:       ## fill the report and supplementary tables from results/; Figure 2
	$(PY) scripts/04_render_report.py

pdf: report   ## report.tex -> PDF (LaTeX); supplementary tables via pandoc and LibreOffice
	$(PY) scripts/05_build_pdf.py
	$(PY) scripts/05_build_pdf.py ../results/supplementary_tables.md Supplementary_Tables

all: analyse experiments pdf   ## everything except training (uses the saved scores)
