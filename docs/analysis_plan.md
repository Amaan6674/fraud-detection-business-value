# Analysis plan for the exploratory sensitivity analyses

Written on 19 December 2026, after the main results were known and before these analyses were
computed. Copied verbatim from the project log; implemented in `scripts/03_run_experiments.py`
(section 11) with the constants in `src/fraudcost/config.py`.

Scope: exploratory additions; no existing method constant, result or key changes.
1. Multiple comparisons. Family = the 21 paired rule comparisons already declared in
   Appendix B (7 per model x 3 models: theory_cal-default, cost-default, cost-f1,
   bayes_cal-cost, bayes_cal-bayes_raw, theory_cal-cost, theory_cal-f1).
   Test: two-sided paired sign-flip permutation test of the pooled sum of per-row cost
   differences, sign flips drawn independently per row (stratified by window; equivalent
   since flips are row-level), 20,000 permutations, seed 13, p = (1 + #|S*| >= |S|)/(1 + B).
   Adjustment: Holm at alpha 0.05 over all 21. Report which comparisons stay significant.
   Assumption: exchangeability of A/B labels per row under H0 (symmetric differences),
   independent rows; same independence assumption as the row bootstrap.
2. Dependence-aware sensitivity. Circular moving-block bootstrap of rows within each
   test window, blocks of consecutive rows covering 10 and 30 minutes of Time
   (block length in rows = window rows * minutes / window span), 2000 reps, seed 17,
   percentile 95% intervals for the same 21 comparisons. Compare with row bootstrap.
   Limitation stated: windows span ~3.4-4.2 h, few blocks; no card id.
3. Shared validation window: argued from code, no experiment (no rule uses validation
   for both calibration and threshold choice; only per-fold rule selection/plateau do).
4. Hybrid rule (exploratory, parameter-free): flag if q >= min(t(A), t*) (union of the
   calibrated amount rule and Elkan t*), reference costs, all three models. Report total
   cost, difference vs amount rule and vs t* (row bootstrap CI, seed 7), small frauds
   (A < 10) caught, legit >= EUR 1,000 flagged, alerts. Motivated by a test-set
   observation (LR 5 of 70 small frauds), hence exploratory; nothing tuned.
