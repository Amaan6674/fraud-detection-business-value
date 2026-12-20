---
title: "Supplementary tables"
author: "Amaan Shaikh · MSc Data Science, Berliner Hochschule für Technik (BHT)"
subtitle: "Decision Thresholds and Estimated Business Cost in Credit-Card Fraud Detection"
---

These tables complement Appendix C of the report. All are generated from the result files in `results/` by `scripts/04_render_report.py`. Policy names follow the report: Default 0.5; F1-tuned threshold; Searched cost threshold (empirical cost search); Value rule = transaction-value rule (amount-dependent rule on Platt-calibrated scores; "Value rule, raw" on raw scores); Cost-derived = cost-derived global threshold (Elkan's *t*\*). *p* is the raw score, *q* the Platt-calibrated score. Rounded values may not add up exactly; computations use unrounded costs.

{{table:app_reliability}}

: Table S1. Reliability bins (predicted probability) on the pooled test windows.

{{table:app_ablation}}

: Table S2. Every rule on raw and Platt scores; difference with 95% paired-bootstrap interval.

{{table:app_bootstrap}}

: Table S3. All paired comparisons: observed difference, 95% interval, per-fold differences and windows in which A was cheaper.

Table S4 gives the total estimated cost (EUR) in every model–scenario combination; bold marks the cheapest rule.

{{table:app_scenarios_lr}}

: Table S4a. Logistic regression, {{n_scen}} scenarios.

{{table:app_scenarios_rf}}

: Table S4b. Random forest, {{n_scen}} scenarios.

{{table:app_scenarios_gb}}

: Table S4c. Gradient boosting, {{n_scen}} scenarios.

{{table:app_review}}

: Table S5. Random forest: review cost per alert (friction and *λ* at base values).

{{table:app_effect}}

: Table S6. Total estimated cost (EUR) by prevention effectiveness *e*.

{{table:app_capacity}}

: Table S7. Alert-budget results for both budget bases (cost-derived threshold, used in Table V of the report, and searched cost threshold): budget summed over the four windows, alerts used, flagged frauds and false alarms, cost and fraud value flagged.

{{table:app_bands_fa}}

: Table S8. False alarms / legitimate transactions by amount band (EUR), pooled test windows. Each band includes its lower and excludes its upper bound (e.g. 200–1,000 means 200 ≤ A < 1,000; ≥ 1,000 means A ≥ 1,000).

{{table:app_bands_det}}

: Table S9. Flagged frauds / frauds by amount band (EUR), pooled test windows; bands as in Table S8.

{{table:app_inference}}

: Table S10. Exploratory inference sensitivity (added after the main study) for the {{n_comp_family}} paired comparisons of Table S3: 95% row bootstrap (as in Table S3), 95% circular moving-block bootstrap within test windows with blocks of {{block_min_lo}} and {{block_min_hi}} minutes, p: two-sided sign-flip permutation p-value ({{perm_reps}} permutations); Holm p: Holm-adjusted p-value over all {{n_comp_family}} comparisons.

{{table:hybrid}}

: Table S11. Exploratory hybrid rule (flag if either the transaction-value rule or the cost-derived threshold flags; nothing tuned), reference costs, pooled test windows. "vs value rule": additional estimated cost of the hybrid. Frauds < 10: flagged frauds below EUR 10; Legit. ≥ 1,000: flagged legitimate transactions of at least EUR 1,000.
