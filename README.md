# Decision Thresholds and Estimated Business Cost in Credit-Card Fraud Detection

Code, results and supplementary material for the MSc research paper
**"Decision Thresholds and Estimated Business Cost in Credit-Card Fraud Detection"**
by Amaan Shaikh, M.Sc. Data Science, Berliner Hochschule für Technik (BHT), Berlin —
module *Business Value and Responsibility in Data Science*.

- Paper: [`report/Amaan_Shaikh_Fraud_Detection_Report.pdf`](report/Amaan_Shaikh_Fraud_Detection_Report.pdf)
- Supplementary Tables S1–S11: [`report/Supplementary_Tables.pdf`](report/Supplementary_Tables.pdf)
  (Markdown: [`results/supplementary_tables.md`](results/supplementary_tables.md))
- Repository: <https://github.com/Amaan6674/fraud-detection-business-value>

> All money amounts in this repository are **estimated** costs under stated assumptions,
> calculated on two days of public 2013 data. They are not realised savings, are not
> annualised and are not a return on investment.

## Overview

A fraud model scores every card payment for its risk of fraud. The score is a prediction; the
business result depends on a separate decision: which payments are investigated and which pass.
This project compares six decision policies for three fraud models on later transactions than
those used to set them, and measures their estimated cost, investigation workload and effect on
different groups of transactions.

## Business motivation

The two possible errors have very different prices. Under the base assumptions of the study,
investigating a legitimate payment costs EUR 12.50 (EUR 2.50 analyst time, a literature-informed
assumption, and EUR 10 customer friction, an illustrative scenario assumption), whereas missing a EUR 100 fraud costs EUR 100. If the model's probabilities are
reliable, investigating such a payment pays off once its chance of fraud exceeds about 11% —
far below the 0.5 threshold that is often left as a software default. Changing the decision
policy does not require retraining the model, so a better policy may add value to a model that
is already in use; whether it does is an empirical and organisational question.

## Research question

How does decision-threshold selection affect estimated business cost in credit-card fraud
detection under literature-informed and explicitly assumed cost parameters for fraud losses,
investigation and customer friction?

- **Q1** How much does cost-based threshold selection improve estimated cost compared with
  conventional rules?
- **Q2** How reliably can a cost-effective threshold be selected when labelled frauds are scarce?
- **Q3** How sensitive are the findings to the uncertain costs?

## Key findings

**Financial impact (Q1).** On 113,923 later transactions (132 frauds), and without retraining,
a threshold derived directly from the costs lowered estimated cost against the 0.5 default by
**34%** for logistic regression and **25%** for a random forest; for gradient boosting the
change was negligible (1%). Models with comparable ranking performance (PR-AUC 0.75 for both the
random forest and gradient boosting) differed in estimated cost at the default threshold
(EUR 10,363 vs EUR 7,900).

**Uncertainty (Q1–Q2).** These reductions are promising but uncertain. Their 95% uncertainty
ranges were EUR −8,708 to −1,107 (logistic regression), EUR −5,606 to −60 (random forest) and
EUR −806 to +382 (gradient boosting). After accounting for the 21 comparisons made, neither the
34% nor the 25% reduction is statistically established, and the random-forest result rests on
relatively few large frauds. Thresholds tuned on the 24–91 frauds available in recent data were
unstable: for logistic regression, the test cost of a searched threshold varied with a standard
deviation of EUR 1,691, against EUR 405 for the cost-derived threshold.

**Sensitivity to costs (Q3).** Across 72 model–cost scenarios, the transaction-value rule had
lower estimated cost than the default in 99% of scenarios and the cost-derived threshold in
92%. No policy was cheapest everywhere; the best choice depended on the model, on probability
quality and on the unmeasured cost of a false alarm. For gradient boosting, the advantage of the
cost-derived threshold disappears above about EUR 12 of friction per false alarm. These shares
describe selected assumptions, not probabilities of success in deployment.

**Investigation capacity.** With a fixed alert budget, working alerts in order of expected loss
(risk × amount) rather than risk score lowered estimated cost by **33–46%** at 25% and 50%
capacity, and value-based ordering was cheaper in 9 of 9 settings. This is a retrospective
evaluation; the differences were not tested for statistical significance and staffing
requirements were not measured.

**Responsibility and stakeholders.** Lower total cost does not mean every stakeholder gains.
For logistic regression, the transaction-value rule had the lowest estimated cost of all
policies but flagged 43 of the 1,268 legitimate payments of at least EUR 1,000 (cost-derived
threshold: 4) and only 5 of the 70 frauds below EUR 10 (cost-derived threshold: 57). An
exploratory hybrid policy flagged 57 of those 70 small frauds at EUR 686 more estimated cost
than the transaction-value rule (about EUR 13 per additional small fraud flagged), with alerts
rising from 120 to 231. The analysis is at transaction level: the data identify neither
customers nor demographic groups, and a flagged fraud is not necessarily a prevented one.

The paper turns these results into a decision framework (Table VI): when to change the
threshold rather than retrain, when a transaction-value rule is appropriate, how to prioritise
alerts under limited capacity, and what to measure before and after adoption.

## Methodology

- **Data.** Public ULB credit-card fraud dataset: 284,807 transactions over two days in
  September 2013, 492 frauds (0.17%); see [`data/README.md`](data/README.md).
- **Evaluation design.** Transactions are sorted by time. In four rolling windows, models learn
  from all earlier data, policies are set on the most recent 10% before the test window, and
  results are measured on the following test window (out-of-time evaluation).
- **Models.** Logistic regression, random forest and histogram gradient boosting, with fixed
  settings (no tuning).
- **Six decision policies.** Default threshold (0.5); F1-tuned threshold; searched cost
  threshold; transaction-value rule on raw and calibrated scores; cost-derived threshold
  (Elkan's cost-matrix threshold with the average fraud amount).
- **Cost model.** A missed fraud costs its amount; a false alarm costs review plus customer
  friction; a flagged fraud costs the review. Review cost (EUR 2.50) is a literature-informed
  assumption, not a measured cost; friction (EUR 10) is an illustrative scenario assumption; the
  fraud-loss multiplier and investigation effectiveness are further scenario assumptions.
- **Reliability checks.** Paired bootstrap uncertainty ranges; sign-flip permutation tests with
  Holm adjustment and a moving-block bootstrap (exploratory, plan in
  [`docs/analysis_plan.md`](docs/analysis_plan.md)); validation resampling of threshold choice;
  24 cost scenarios per model plus review-cost and effectiveness sensitivity; fixed alert
  budgets; fixed-policy break-even friction cost.

## Repository structure

```
README.md                    this file
LICENSE                      MIT licence for the original code
CITATION.cff                 citation metadata
Makefile                     setup, test and pipeline commands
requirements.txt             pinned Python dependencies
pyproject.toml               package definition (installs src/fraudcost)
data/README.md               dataset source, licence, download and checksum (data not included)
docs/analysis_plan.md        dated plan of the exploratory sensitivity analyses
src/fraudcost/
  config.py                  all fixed settings: folds, models, costs, grid, seeds, scenarios
  data.py                    loading, time ordering, features, rolling folds
  models.py                  the three model pipelines
  costs.py                   per-transaction cost model
  policies.py                decision rules, threshold searches, Platt scaling
  stats.py                   paired bootstrap, sign-flip test, Holm, block bootstrap
  evaluation.py              calibration, ablation, validation resampling, robustness,
                             alert budgets, amount bands, break-even
  plots.py                   Figure 2 (cost curve)
scripts/
  01_train_models.py         train 3 models x 4 folds, save scores
  02_analyse_costs.py        base cost analysis, sensitivity, Figure 2
  03_run_experiments.py      further experiments and the exploratory sensitivity analyses
  04_render_report.py        fill the paper and supplementary tables from results/; Figures 1, 3
  05_build_pdf.py            report.tex -> PDF (latexmk, IEEEtran); supplementary tables
                             Markdown -> DOCX (pandoc) -> PDF (LibreOffice)
tests/test_costs.py          unit tests (no dataset needed)
report/
  report_template.tex        paper source with a placeholder for every number and table
  report.tex                 rendered paper (generated)
  references.bib             bibliography
  supplementary_template.md  supplementary tables with placeholders
  reference.docx             page and font settings for the supplementary tables
  Amaan_Shaikh_Fraud_Detection_Report.pdf   the paper (generated)
  Supplementary_Tables.pdf                  Supplementary Tables S1-S11 (generated)
results/
  predictions.npz            saved model scores for all folds (input to every later step)
  train_log.txt              training log (fold sizes, run time)
  summary.json, *.csv        base analysis (step 2)
  experiments/               further experiments (step 3)
  figures/                   Figures 1-3 (vector PDF)
  report_values.json         every value inserted into the paper, by key
  supplementary_tables.md    Supplementary Tables S1-S11 (Markdown)
```

Every number, table and figure in the paper is generated from `results/` by the scripts; only
literature figures and fixed settings are written into the text directly.

## Installation

Requirements:

- Python 3.13 (tested with 3.13.7); package versions are pinned in `requirements.txt`.
- GNU Make.
- Only to rebuild the PDFs: a LaTeX distribution with `latexmk`, BibTeX and the IEEEtran class
  (TeX Live, or TinyTeX with `tlmgr install ieeetran`), pandoc, LibreOffice and poppler
  (`pdfinfo`, `pdftotext`). On macOS: `brew install pandoc poppler` and
  `brew install --cask libreoffice mactex-no-gui`.

```
git clone https://github.com/Amaan6674/fraud-detection-business-value.git
cd fraud-detection-business-value
make setup        # creates .venv, installs the pinned packages and the fraudcost package
```

## Reproducing the results

```
make test         # 18 unit tests; no dataset needed
# download data/creditcard.csv first (see data/README.md)
make all          # steps 2-5 from the saved scores: analyses, paper and supplementary PDFs
```

| Step | Command | Needs | Writes |
|---|---|---|---|
| 1 | `make train` (optional, ~9 min) | dataset | `results/predictions.npz`, `results/train_log.txt` |
| 2 | `make analyse` | saved scores | `results/summary.json`, `model_performance.csv`, `policy_results.csv`, `sensitivity*.csv`, `alert_budget.csv`, `figures/figure1_cost_curve.pdf` |
| 3 | `make experiments` | saved scores, dataset (`Time`, check of `Class`/`Amount`) | `results/experiments/*.csv`, `experiments_summary.json` |
| 4 | `make report` | results, dataset (`Time`) | `report/report.tex`, `results/supplementary_tables.md`, `results/report_values.json`, Figures 1 and 3 |
| 5 | `make pdf` | LaTeX, pandoc, LibreOffice, poppler | `report/Amaan_Shaikh_Fraud_Detection_Report.pdf`, `report/Supplementary_Tables.pdf` |

Step 5 also checks the layout: at most 8 pages of main text, no undefined references or
citations, and reports overfull lines. Steps 2–4 do not need LaTeX: `make analyse experiments
report` reproduces every result file and the rendered `report.tex`.

**Exact reproduction.** All reported numbers come from the saved scores:

```
shasum -a 256 results/predictions.npz
# 24706211aefbc11f754af7a1738e6da3c10d0fc1a1ceac55ca0c5cf78c1888bf
```

Steps 2–5 reproduce all files exactly from these scores. Retraining (`make train`) overwrites
them: random-forest probabilities were not bit-identical between two training runs on the same
machine, so retraining can change reported figures slightly.

**Reproduction check (20 December 2026).** The procedure above was run on a fresh clone of this
repository (commit `d839fd8`) in a new virtual environment created by `make setup` (macOS,
Python 3.13.7, pinned packages), with the dataset verified by its checksum. `make test` passed
(18 tests) and `make all` regenerated `results/report_values.json`, `report/report.tex`,
`results/supplementary_tables.md` and every CSV and JSON result file byte-for-byte identical to
the committed versions; the regenerated PDFs (paper, supplementary tables, figures) had identical
text and rendering and differed only in their embedded creation dates. Retraining (step 1) was not
part of this check.

If the package is also installed elsewhere on the machine, check that this copy is used:

```
.venv/bin/python -c "import fraudcost; print(fraudcost.__file__)"   # should point into src/
```

## Where to find each result

| Paper element | Generated from |
|---|---|
| Table III, Figure 1 (cost breakdown), Table C4 | `results/experiments/base_policies.csv`, `predictions.npz` |
| Table C2, Table C5, Supplementary Tables S1–S2 | `results/experiments/calibration.csv`, `reliability.csv`, `ablation.csv` |
| Section IV-C, Table C1, Supplementary Table S3 | `results/experiments/bootstrap.csv` |
| Figure 2 (cost curve) | step 2 (`results/summary.json`) |
| Figure 3 (Appendix C) | `results/experiments/stability_pooled.csv` |
| Table IV, Tables C6 and C8, Supplementary Table S4 | `results/experiments/scenarios.csv`, `robustness.csv` |
| Table V, Supplementary Table S7 | `results/experiments/capacity.csv` |
| Table C7 | `results/experiments/experiments_summary.json` (break-even) |
| Table C9, Supplementary Tables S8–S9 | `results/experiments/amount_bands.csv` |
| Supplementary Tables S5–S6 | `results/sensitivity_review_cost.csv`, `results/experiments/effectiveness.csv` |
| Table VI (decision framework) | values from the rows above, via `results/report_values.json` |
| Section IV-C and Appendix C (multiple-comparison and time-cluster checks), Supplementary Table S10 | `results/experiments/inference_sensitivity.csv` |
| Section V-B (hybrid policy), Supplementary Table S11 | `results/experiments/hybrid_policy.csv` |

## Dataset

*Credit Card Fraud Detection* (Version 3), Machine Learning Group – ULB, Kaggle,
<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>, licensed under the Open Database
License (ODbL). The dataset is not included; [`data/README.md`](data/README.md) explains how to
download and verify it. Please cite the dataset and A. Dal Pozzolo et al., "Calibrating
Probability with Undersampling for Unbalanced Classification," *IEEE SSCI*, 2015.

## Limitations

1. Review cost, friction cost, fraud-loss multiplier and investigation effectiveness are
   assumptions; the tested ranges are illustrative, not empirically bounded.
2. Two days of anonymised 2013 data; fraud patterns and costs differ today. Results cannot be
   annualised.
3. Only 132 test frauds, so many uncertainty ranges are wide; the main cost reductions are not
   statistically established after adjustment for multiple comparisons.
4. Uncertainty ranges ignore model-training uncertainty and repeated cards (no card identifiers).
5. Decisions are binary (investigate or pass); capacity ranking is retrospective within
   windows, not a real-time simulation.
6. One dataset and models with fixed, untuned settings.
7. Responsibility findings are transaction-level; customer-level harm, demographic fairness and
   actual fraud prevention are not observed.

## Citation

If you use this code or its results, please cite the paper and this repository
(see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{shaikh2026fraudthresholds,
  author       = {Shaikh, Amaan},
  title        = {Decision Thresholds and Estimated Business Cost in Credit-Card Fraud Detection},
  howpublished = {MSc research paper, Business Value and Responsibility in Data Science,
                  Berliner Hochschule f{\"u}r Technik (BHT), Berlin},
  year         = {2026},
  note         = {Code and data: https://github.com/Amaan6674/fraud-detection-business-value}
}
```

## Licence

- Original code (`src/`, `scripts/`, `tests/`, build files): [MIT](LICENSE).
- Dataset and files derived from it (`results/predictions.npz` and the result files computed
  from it): Open Database License (ODbL), with attribution to the Machine Learning Group – ULB;
  see [`data/README.md`](data/README.md).
- The paper and supplementary tables are the author's work; please cite them as above.

## Author

Amaan Shaikh — M.Sc. Data Science, Berliner Hochschule für Technik (BHT), Berlin, Germany.
