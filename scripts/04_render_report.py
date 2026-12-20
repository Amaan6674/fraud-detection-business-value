"""Step 4: Figure 2, all tables and every number of the report, from results/.

The report text lives in report/report_template.tex, the supplementary tables in
report/supplementary_template.md, both with placeholders:
  {{key}}            a formatted number or string from VALUES
  {{table:name}}     a markdown table rendered from results/
Rendering fails if any placeholder is unknown, so no number in report/report.tex or
results/supplementary_tables.md is typed by hand. All values are also written to
results/report_values.json, so each number can be traced.
"""

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraudcost import config as C  # noqa: E402

R1, R2 = C.RESULTS, C.RESULTS_EXP
RENDER = [(C.REPORT_DIR / "report_template.tex", C.REPORT_DIR / "report.tex"),
          (C.REPORT_DIR / "supplementary_template.md", C.RESULTS / "supplementary_tables.md")]
VALUES = C.RESULTS / "report_values.json"
ML = {"lr": "Logistic regression", "rf": "Random forest", "gb": "Gradient boosting"}
MS = {"lr": "LR", "rf": "RF", "gb": "GB"}
MINUS = "−"
EXAMPLE_AMOUNT = 100.0   # EUR; illustrative amount for the worked example in the introduction


def eur(x, sign=False):
    s = f"{abs(x):,.0f}"
    if sign:
        return (MINUS if x < -0.5 else "+") + s if round(x) != 0 else "0"
    return (MINUS if x < -0.5 else "") + s


def pct(x, d=0, sign=False):
    s = f"{abs(x):.{d}f}"
    if sign:
        return (MINUS if x < 0 else "+") + s + "%"
    return (MINUS if x < 0 else "") + s + "%"


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", MINUS)


def ci(lo, hi):
    return f"\\[{eur(lo, True)}; {eur(hi, True)}\\]"


def main():
    s1 = json.loads((R1 / "summary.json").read_text())
    s2 = json.loads((R2 / "experiments_summary.json").read_text())
    base = pd.read_csv(R2 / "base_policies.csv")
    tot = base.pivot(index="policy", columns="model", values="total_eur")
    perf = pd.read_csv(R1 / "model_performance.csv").set_index("model")
    cal = pd.read_csv(R2 / "calibration.csv").set_index(["model", "scores"])
    rel = pd.read_csv(R2 / "reliability.csv")
    abl = pd.read_csv(R2 / "ablation.csv")
    stab = pd.read_csv(R2 / "stability_pooled.csv").set_index(["model", "policy"])
    rob = pd.read_csv(R2 / "robustness.csv").set_index(["model", "policy"])
    cap = pd.read_csv(R2 / "capacity.csv")
    eff = pd.read_csv(R2 / "effectiveness.csv").pivot_table(index=["model", "effect"],
                                                            columns="policy", values="total")
    bands = pd.read_csv(R2 / "amount_bands.csv")
    sel = pd.read_csv(R2 / "policy_selection.csv").set_index("model")
    boot = pd.read_csv(R2 / "bootstrap.csv").set_index(["model", "comparison"])
    z = np.load(C.PREDICTIONS)
    y, amount = z["y"], z["amount"]
    V, T = {}, {}

    # --- data and design ----------------------------------------------------------
    d = s1["dataset"]
    V.update(n_rows=f"{d['rows']:,}", n_frauds=f"{d['frauds']:,}",
             fraud_rate=pct(100 * d["frauds"] / d["rows"], 2), test_rows=f"{d['test_rows']:,}",
             test_frauds=str(d["test_frauds"]), no_model=eur(d["test_fraud_value_eur"]),
             mean_fraud_amt=eur(d["mean_fraud_amount_eur"]),
             mean_legit_amt=eur(d["mean_legit_amount_eur"]),
             wedge_fp_anchor=num(0.5 * 0.0175 * d["mean_legit_amount_eur"], 2),
             grid_size=str(s1["threshold_grid_size"]))
    vf = [f["val_frauds"] for f in s1["folds"]]
    V.update(val_frauds_min=str(min(vf)), val_frauds_max=str(max(vf)))
    rates = []
    for i in range(4):
        rates.append((100 * y[z[f"val_idx_{i}"]].mean(), 100 * y[z[f"test_idx_{i}"]].mean()))
    V.update(f1_val_rate=pct(rates[0][0], 2), f1_test_rate=pct(rates[0][1], 3))
    df = pd.read_csv(C.DATA_CSV, usecols=["Time"]).sort_values("Time", kind="stable")["Time"].to_numpy()
    hrs = [(df[z[f"test_idx_{i}"]].max() - df[z[f"test_idx_{i}"]].min()) / 3600 for i in range(4)]
    V.update(test_hours=f"{sum(hrs):.0f}", window_hours_min=f"{min(hrs):.1f}", window_hours_max=f"{max(hrs):.1f}")
    ratio = [max(a, b) / min(a, b) for a, b in rates]
    V["prev_shift_max"] = f"{max(ratio):.1f}"
    T["design"] = "\n".join([
        "| Fold | Training | Validation | Test | Validation frauds | Test frauds | Test fraud value (EUR) |",
        "|:--|:--|:--|:--|--:|--:|--:|",
        *[f"| {i + 1} | 0–{50 + 10 * i}% | {50 + 10 * i}–{60 + 10 * i}% | {60 + 10 * i}–{70 + 10 * i}% "
          f"| {f['val_frauds']} | {f['test_frauds']} | {eur(f['test_fraud_value_eur'])} |"
          for i, f in enumerate(s1["folds"])],
        f"| **Total** | | | | | **{d['test_frauds']}** | **{eur(d['test_fraud_value_eur'])}** |"])
    t_el = [t for m in C.MODELS for t in s1["thresholds"][m]["theory_cal"]]
    V.update(elkan_t_min=num(min(t_el), 3), elkan_t_max=num(max(t_el), 3))

    # --- main results ---------------------------------------------------------------
    pl = {"default": "Default threshold (0.5)", "f1": "F1-tuned threshold", "cost": "Searched cost threshold",
          "bayes_raw": "Transaction-value rule, raw scores", "bayes_cal": "Transaction-value rule",
          "theory_cal": "Cost-derived threshold"}
    rows = ["| Decision policy | Logistic regression | vs default | Random forest | vs default | Gradient boosting | vs default |",
            "|:--------------------------|------:|-----:|------:|-----:|------:|-----:|"]
    for p in C.POLICIES:
        cells = []
        for m in C.MODELS:
            v, dflt = tot.loc[p, m], tot.loc["default", m]
            ch = 100 * (v / dflt - 1)
            cells += [eur(v), "—" if p == "default" else pct(ch, 1 if abs(ch) < 1 else 0, True)]
        rows.append(f"| {pl[p]} | " + " | ".join(cells) + " |")
    T["main"] = "\n".join(rows)
    for m in C.MODELS:
        for p in C.POLICIES:
            V[f"tot_{m}_{p}"] = eur(tot.loc[p, m])
            V[f"sav_{m}_{p}"] = pct(100 * (1 - tot.loc[p, m] / tot.loc["default", m]), 0)
    V["spread_default"] = eur(tot.loc["default"].max() - tot.loc["default"].min())
    V["spread_default_pct"] = pct(100 * (tot.loc["default"].max() / tot.loc["default"].min() - 1), 0)
    best = tot.min()
    V.update(best_min=eur(best.min()), best_max=eur(best.max()),
             spread_best=eur(best.max() - best.min()),
             spread_best_pct=pct(100 * (best.max() / best.min() - 1), 1),
             spread_elkan=eur(tot.loc["theory_cal"].max() - tot.loc["theory_cal"].min()))
    V.update(fig1_default=eur(s1["figure1"]["default_total_eur"]),
             fig1_min=eur(s1["figure1"]["min_total_eur"]),
             fig1_t=num(s1["figure1"]["min_threshold"], 2))
    # flat region of Figure 1: grid thresholds whose pooled RF test cost is within 10%
    # of the curve's minimum (descriptive only; not used by any decision rule)
    from fraudcost.costs import breakdown
    te_all = np.concatenate([z[f"test_idx_{i}"] for i in range(len(C.FOLDS))])
    p_rf = np.concatenate([z[f"{s1['best_model']}_test_{i}"] for i in range(len(C.FOLDS))])
    g1 = C.THRESHOLD_GRID[(C.THRESHOLD_GRID >= C.FIG1_XLIM[0]) & (C.THRESHOLD_GRID <= C.FIG1_XLIM[1])]
    c1 = np.array([breakdown(p_rf >= t, y[te_all].astype(bool), amount[te_all])["total_eur"] for t in g1])
    flat = g1[c1 <= 1.10 * c1.min()]
    V.update(fig1_flat_lo=num(flat.min(), 2), fig1_flat_hi=num(flat.max(), 2))
    for m in C.MODELS:
        ts = s1["thresholds"][m]["cost"]
        V[f"search_{m}_min"], V[f"search_{m}_max"] = num(min(ts), 3), num(max(ts), 2)
    V["lr_f2_t"] = num(s1["thresholds"]["lr"]["cost"][1], 2)
    V["lr_f2_cost"] = eur(base.set_index(["model", "policy"]).loc[("lr", "cost"), "fold2_eur"])
    V["lr_f2_elkan"] = eur(base.set_index(["model", "policy"]).loc[("lr", "theory_cal"), "fold2_eur"])
    for m in C.MODELS:
        V[f"sel_{m}"] = eur(sel.loc[m, "test_total_eur"])
        V[f"sel_{m}_sav"] = pct(100 * (1 - sel.loc[m, "test_total_eur"] / sel.loc[m, "default_eur"]), 0)

    # break-even and trade-off (fixed policies)
    for m in C.MODELS:
        b = s2["break_even"][m]
        V[f"be_{m}"] = eur(b["break_even_friction_eur"])
        V[f"to_{m}_tp"] = str(b["elkan"]["tp"] - b["default"]["tp"])
        V[f"to_{m}_fp"] = str(b["elkan"]["fp"] - b["default"]["fp"])
        V[f"to_{m}_missed"] = eur(b["default"]["missed_eur"] - b["elkan"]["missed_eur"])
        V[f"to_{m}_rf"] = eur(b["elkan"]["review_eur"] + b["elkan"]["friction_eur"]
                              - b["default"]["review_eur"] - b["default"]["friction_eur"])
        V[f"to_{m}_total"] = eur(b["default"]["total_eur"] - b["elkan"]["total_eur"])

    # illustrative example for the introduction: base costs applied to a chosen amount
    # (EXAMPLE_AMOUNT is an illustration, not a result; the formula is rule (5) of Appendix B)
    fp_cost = C.C_REVIEW + C.C_FRICTION
    V.update(ex_amount=eur(EXAMPLE_AMOUNT), ex_review=f"{C.C_REVIEW:.2f}", ex_friction=eur(C.C_FRICTION),
             ex_fp=f"{fp_cost:.2f}", ex_ratio=f"{EXAMPLE_AMOUNT / fp_cost:.0f}",
             ex_t=pct(100 * fp_cost / (C.EFFECT * C.SHARE * EXAMPLE_AMOUNT + C.C_FRICTION), 0))
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig_breakdown(base, C.FIGURES / "figure_cost_breakdown.pdf")

    # --- calibration and ablation table -----------------------------------------------------
    rows = ["| Model | Scores | Brier ×10⁴ | Brier skill | Intercept | Slope | Cost-derived total (EUR) | Value rule total (EUR) |",
            "|:-----|:---------|-----:|-----:|------:|-----:|---------------:|---------------:|"]
    a = abl[abl.scores != "cal_minus_raw"].set_index(["model", "rule", "scores"]).total_eur
    dlt = abl[abl.scores == "cal_minus_raw"].set_index(["model", "rule"])
    for m in C.MODELS:
        for tag, lab in (("raw", "raw"), ("platt", "Platt")):
            c = cal.loc[(m, tag)]
            unreliable = (m == "rf" and tag == "raw")
            ic = "n/a¹" if unreliable else num(c.cal_intercept, 2)
            sl = "n/a¹" if unreliable else num(c.cal_slope, 2)
            k = "raw" if tag == "raw" else "cal"
            rows.append(f"| {MS[m]} | {lab} | {num(c.brier * 1e4, 2)} | {num(c.brier_skill, 2)} | {ic} | {sl} "
                        f"| {eur(a[(m, 'elkan', k)])} | {eur(a[(m, 'amount', k)])} |")
        de, da = dlt.loc[(m, "elkan")], dlt.loc[(m, "amount")]
        rows.append(f"| {MS[m]} | Platt − raw | | | | | {eur(de.total_eur, True)} {ci(de.ci_low, de.ci_high)} "
                    f"| {eur(da.total_eur, True)} {ci(da.ci_low, da.ci_high)} |")
    T["calibration"] = "\n".join(rows)
    for m in C.MODELS:
        de = dlt.loc[(m, "elkan")]
        V[f"abl_{m}_elkan"] = eur(de.total_eur, True)
        V[f"abl_{m}_elkan_ci"] = ci(de.ci_low, de.ci_high)
        V[f"abl_{m}_elkan_raw"] = eur(a[(m, "elkan", "raw")])
        V[f"abl_{m}_cost_raw"] = eur(a[(m, "cost", "raw")])
        for r in ("default", "f1", "cost"):
            V[f"abl_{m}_{r}_d"] = eur(dlt.loc[(m, r)].total_eur, True)
    V["abl_search_max_abs"] = eur(max(abs(dlt.loc[(m, r)].total_eur) for m in C.MODELS for r in ("f1", "cost")))
    rr = rel[(rel.model == "rf") & (rel.scores == "platt") & (rel.bin_low == 0.01)].iloc[0]
    V.update(rel_rf_n=f"{int(rr.n):,}", rel_rf_frauds=str(int(rr.frauds)),
             rel_rf_pred=pct(100 * rr.mean_predicted, 1), rel_rf_obs=pct(100 * rr.observed_rate, 1))
    V["rf_zero_share"] = pct(100 * s2["zero_score_mechanism"]["rf"]["share_test_scores_exactly_zero"], 0)
    V["bss_min"] = num(cal.brier_skill.min(), 2)
    V["bss_max"] = num(cal.brier_skill.max(), 2)
    for m in C.MODELS:
        V[f"pr_{m}"] = num(perf.loc[m, "pr_auc_mean"], 2)
        V[f"pr_{m}_min"], V[f"pr_{m}_max"] = num(perf.loc[m, "pr_auc_min"], 2), num(perf.loc[m, "pr_auc_max"], 2)
    V["roc_min"], V["roc_max"] = num(perf.roc_auc_mean.min(), 2), num(perf.roc_auc_mean.max(), 2)

    # --- uncertainty table ------------------------------------------------------------
    comps = [("theory_cal-default", "Cost-derived − default"), ("cost-default", "Searched cost − default"),
             ("cost-f1", "Searched cost − F1-tuned"), ("theory_cal-cost", "Cost-derived − searched cost"),
             ("bayes_cal-cost", "Transaction-value − searched cost")]
    rows = ["| Comparison (A − B) | " + " | ".join(ML[m] for m in C.MODELS) + " |",
            "|:----------------------|:---------------------|:---------------------|:---------------------|"]
    for k, lab in comps:
        cells = []
        for m in C.MODELS:
            b = boot.loc[(m, k)]
            sig = (b.ci_high < 0) or (b.ci_low > 0)
            o = eur(b.observed, True)
            cells.append(f"{'**' + o + '**' if sig else o} {ci(b.ci_low, b.ci_high)} ({int(b.folds_negative)}/4)")
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    T["uncertainty"] = "\n".join(rows)
    for m in C.MODELS:
        b = boot.loc[(m, "theory_cal-default")]
        V[f"bs_{m}_el"] = eur(b.observed, True)
        V[f"bs_{m}_el_ci"] = ci(b.ci_low, b.ci_high)
        V[f"bs_{m}_el_folds"] = ", ".join(eur(b[f"fold{i}"], True) for i in range(1, 5))
    V["n_boot_comparisons"] = str(len(boot))

    # --- stability ----------------------------------------------------------------------
    for m in C.MODELS:
        for p in ("cost", "f1", "plateau", "elkan", "bayes_cal"):
            V[f"st_{m}_{p}_sd"] = eur(stab.loc[(m, p), "sd_eur"])
            V[f"st_{m}_{p}_mean"] = eur(stab.loc[(m, p), "mean_eur"])
    sr = pd.read_csv(R2 / "stability.csv")
    lr2 = sr[(sr.model == "lr") & (sr.fold == 2)].iloc[0]
    V.update(st_lr_f2_p10=num(lr2.t_cost_p10, 3), st_lr_f2_p90=num(lr2.t_cost_p90, 2))
    V["stab_reps"] = str(C.STAB_REPS)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig_stability(stab, C.FIGURES / "figure_validation_resampling.pdf")

    # --- robustness ---------------------------------------------------------------------
    # main-text table: business-facing columns; maximum and per-model regret go to Appendix C
    rows = ["| Decision policy | Lower cost than default | Median reduction | Worst-case reduction | Cheapest policy "
            "| Average additional cost vs cheapest |",
            "|:--------------------|------:|------:|------:|-------:|------:|"]
    for p in C.POLICIES[1:]:
        r = rob.loc[("all", p)]
        rows.append(f"| {pl[p]} | {pct(r.beats_default_pct, 0)} | {pct(r.saving_median, 0)} | {pct(r.saving_worst, 0)} "
                    f"| {pct(r.cheapest_pct, 0)} | {pct(r.regret_mean_pct, 1)} |")
    T["robustness"] = "\n".join(rows)
    rows = ["| Decision policy | Mean regret, all | Max regret, all | Mean regret LR | Mean regret RF | Mean regret GB |",
            "|:--------------------|------:|------:|------:|------:|------:|"]
    for p in C.POLICIES[1:]:
        r = rob.loc[("all", p)]
        rows.append(f"| {pl[p]} | {pct(r.regret_mean_pct, 1)} | {pct(r.regret_max_pct, 0)} | "
                    + " | ".join(pct(rob.loc[(m, p), "regret_mean_pct"], 0) for m in C.MODELS) + " |")
    T["app_robust_regret"] = "\n".join(rows)
    for p in C.POLICIES[1:]:
        r = rob.loc[("all", p)]
        V[f"rob_{p}_beat"] = pct(r.beats_default_pct, 0)
        V[f"rob_{p}_regret"] = pct(r.regret_mean_pct, 1)
        V[f"rob_{p}_maxregret"] = pct(r.regret_max_pct, 0)
        V[f"rob_{p}_cheapest"] = pct(r.cheapest_pct, 0)
        V[f"rob_{p}_median"] = pct(r.saving_median, 0)
        for m in C.MODELS:
            V[f"rob_{m}_{p}_regret"] = pct(rob.loc[(m, p), "regret_mean_pct"], 1)
            V[f"rob_{m}_{p}_cheapest"] = pct(rob.loc[(m, p), "cheapest_pct"], 0)
    V["n_scen"] = str(len(C.SENS_FRICTION) * len(C.SENS_SHARE))
    V["n_scen_all"] = str(3 * len(C.SENS_FRICTION) * len(C.SENS_SHARE))
    sc = pd.read_csv(R2 / "scenarios.csv")
    V["med_cost_t_max"] = num(sc.median_cost_threshold.max(), 2)
    V["med_cost_t_max_rf"] = num(sc[sc.model == "rf"].median_cost_threshold.max(), 2)

    # --- effectiveness ------------------------------------------------------------------
    for m in C.MODELS:
        for e in C.EFFECTS:
            r = eff.loc[(m, e)]
            V[f"eff_{m}_{int(e * 100)}_elkan_sav"] = pct(100 * (1 - r.theory_cal / r.default), 0)
            V[f"eff_{m}_{int(e * 100)}_best"] = pl[r.idxmin()]

    # --- capacity -----------------------------------------------------------------------
    c = cap[cap.capacity_basis == "theory_cal"]
    rows = ["| Capacity | Model | Budget | Raw score | Expected loss | Net benefit (alerts used) |",
            "|:--|:--|--:|--:|--:|--:|"]
    for frac in C.BUDGET_FRACTIONS:
        for m in C.MODELS:
            g = c[(c.model == m) & (c.fraction == frac)].set_index("ranking")
            vals = {k: g.loc[k, "total_eur"] for k in C.RANKINGS}
            bst = min(vals, key=vals.get)
            # bold every ranking tied with the cheapest (to the cent)
            win = {k for k in vals if vals[k] - vals[bst] < 0.005}
            f = lambda k: ("**" + eur(vals[k]) + "**") if k in win else eur(vals[k])  # noqa: E731
            rows.append(f"| {int(frac * 100)}% | {MS[m]} | {int(g.loc['probability', 'budget'])} | {f('probability')} "
                        f"| {f('expected_loss')} | {f('net_benefit')} ({int(g.loc['net_benefit', 'alerts'])}) |")
    T["capacity"] = "\n".join(rows)
    for m in C.MODELS:
        for frac in (0.25, 0.5):
            g = c[(c.model == m) & (c.fraction == frac)].set_index("ranking").total_eur
            V[f"cap_{m}_{int(frac * 100)}_el_vs_p"] = pct(100 * (1 - g.expected_loss / g.probability), 0)
    rf25 = c[(c.model == "rf") & (c.fraction == 0.25)].set_index("ranking")
    V.update(cap_rf25_p_tp=str(int(rf25.loc["probability", "tp"])), cap_rf25_el_tp=str(int(rf25.loc["expected_loss", "tp"])),
             cap_rf25_p_val=eur(rf25.loc["probability", "caught_value_eur"]),
             cap_rf25_el_val=eur(rf25.loc["expected_loss", "caught_value_eur"]))
    sv = [100 * (1 - c[(c.model == m) & (c.fraction == f)].set_index("ranking").total_eur.loc["expected_loss"]
                 / c[(c.model == m) & (c.fraction == f)].set_index("ranking").total_eur.loc["probability"])
          for m in C.MODELS for f in (0.25, 0.5)]
    V["cap_sav_min"], V["cap_sav_max"] = pct(min(sv), 0), pct(max(sv), 0)

    # --- amount bands -------------------------------------------------------------------
    bd = bands[bands.model == "rf"].set_index(["policy", "band_low"])
    top = 1000
    V["band_top_n"] = f"{int(bd.loc[('default', top), 'n_legit']):,}"
    for p, k in (("default", "dflt"), ("theory_cal", "elkan"), ("bayes_cal", "amt")):
        V[f"band_{k}_top_fpr"] = pct(bd.loc[(p, top), "fpr_pct"], 2 if p == "default" else 1)
        V[f"band_{k}_top_fa"] = str(int(bd.loc[(p, top), "false_alarms"]))
        V[f"band_{k}_small_det"] = pct(bd.loc[(p, 0), "detection_pct"], 0)
    V["band_small_frauds"] = str(int(bd.loc[("default", 0), "n_fraud"]))
    V["band_amt_fa_total"] = str(int(bands[(bands.model == "rf") & (bands.policy == "bayes_cal")].false_alarms.sum()))

    # --- further values used in the text --------------------------------------------
    rb = bands[bands.model == "rf"].set_index(["policy", "band_low"])
    V["band_amt_small_tp"] = str(int(rb.loc[("bayes_cal", 0), "frauds_caught"]))
    V["band_elkan_small_tp"] = str(int(rb.loc[("theory_cal", 0), "frauds_caught"]))
    bt = base.set_index(["model", "policy"]).total_eur
    V["to_rf_net"] = eur(abs(bt[("rf", "theory_cal")] - bt[("rf", "default")]))
    cp = c.pivot_table(index=["fraction", "model"], columns="ranking", values="total_eur")
    others = cp[["probability", "expected_loss"]].min(axis=1)
    nb_win = int((cp.net_benefit < others - 0.005).sum())
    nb_tie = int(((cp.net_benefit - others).abs() <= 0.005).sum())
    V.update(cap_settings=str(len(cp)), cap_nb_wins=str(nb_win), cap_nb_ties=str(nb_tie),
             cap_nb_losses=str(len(cp) - nb_win - nb_tie),
             cap_both_beat=str(int(((cp.expected_loss < cp.probability)
                                    & (cp.net_benefit < cp.probability)).sum())))
    V["n_boot_shown"] = str(len(comps) * len(C.MODELS))
    V["n_abl_ci"] = str(int((abl.scores == "cal_minus_raw").sum()))
    V["n_abl_shown"] = str(2 * len(C.MODELS))
    V["bss_lr_raw"] = num(cal.loc[("lr", "raw"), "brier_skill"], 2)
    V["bss_lr_cal"] = num(cal.loc[("lr", "platt"), "brier_skill"], 2)
    rv = pd.read_csv(R1 / "sensitivity_review_cost.csv")
    V.update(rev_lo=num(rv.c_review.min(), 0), rev_hi=num(rv.c_review.max(), 0),
             rev_elkan_min=pct(rv.saving_elkan_pct.min(), 0), rev_elkan_max=pct(rv.saving_elkan_pct.max(), 0))

    exploratory(V, T)
    appendix(V, T, z, base, cal)

    # --- render -------------------------------------------------------------------------
    for template, out_path in RENDER:
        render(template, out_path, V, T)
    VALUES.write_text(json.dumps(V, indent=1, ensure_ascii=False))


def render(template, out_path, V, T):
    """Fill {{key}} and {{table:name}} (LaTeX templates also accept {{table:name|colspec}})."""
    src = template.read_text()
    tex = template.suffix == ".tex"
    keys = set(re.findall(r"\{\{([^}]+)\}\}", src))
    tkey = lambda k: k[6:].split("|")[0]  # noqa: E731
    missing = [k for k in keys if (tkey(k) not in T if k.startswith("table:") else k not in V)]
    if missing:
        raise SystemExit(f"unknown placeholders in {template.name}: {sorted(missing)}")

    def table(m_):
        name, _, spec = m_.group(1).partition("|")
        return md_table_to_tex(T[name], spec or None) if tex else T[name]
    out = re.sub(r"\{\{table:([^}]+)\}\}", table, src)
    out = re.sub(r"\{\{([^}]+)\}\}", lambda m_: tex_inline(V[m_.group(1)]) if tex else V[m_.group(1)], out)
    out_path.write_text(out)
    print(f"rendered {out_path} ({len(keys)} placeholders)")


# --- Markdown -> LaTeX for values and tables (the numbers are the same strings) -----------
TEXT_MAP = {"−": "\\textminus{}", "–": "--", "—": "---", "×": "$\\times$", "≥": "$\\geq$",
            "≤": "$\\leq$", "λ": "$\\lambda$", "Ā": "$\\bar{A}$", "σ": "$\\sigma$", "Σ": "$\\Sigma$",
            "Δ": "$\\Delta$", "·": "$\\cdot$", "≈": "$\\approx$", "…": "\\ldots{}",
            "\u00a0": "~", "⌊": "$\\lfloor$", "⌋": "$\\rfloor$", "→": "$\\to$", "<": "$<$", ">": "$>$"}
MATH_MAP = {"−": "-", "λ": "\\lambda{}", "Ā": "\\bar{A}", "σ": "\\sigma{}", "Σ": "\\Sigma{}", "×": "\\times{}",
            "≥": "\\geq{}", "≤": "\\leq{}", "Δ": "\\Delta{}", "\u00a0": "\\,"}


def _math(x):
    x = re.sub(r"(\S+?)~(\w+)~", r"\1_{\2}", x)
    for k, v in MATH_MAP.items():
        x = x.replace(k, v)
    return x.replace(" ", "\\,")


def tex_inline(s):
    s = str(s)
    code = []
    s = re.sub(r"`([^`]+)`", lambda m_: code.append(m_.group(1)) or f"@@CODE{len(code) - 1}@@", s)
    s = s.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
    s = s.replace("\\[", "[").replace("\\]", "]")
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*(\w)\*\\\*", lambda m_: f"${m_.group(1)}^{{*}}$", s)       # *t*\*
    s = re.sub(r"(?<![\w\\])(\w)\\\*", lambda m_: f"${m_.group(1)}^{{*}}$", s)  # t\*
    s = re.sub(r"\*([^*]+?)\*", lambda m_: f"${_math(m_.group(1))}$", s)
    s = re.sub(r"(\w)~(\w+)~", lambda m_: f"${m_.group(1)}_{{{m_.group(2)}}}$", s)
    s = re.sub(r"(\d+)\^([^^]+)\^", lambda m_: f"${m_.group(1)}^{{{_math(m_.group(2))}}}$", s)
    sup = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-"))
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m_: "\\textsuperscript{" + "".join(sup[c] for c in m_.group(0))
               .replace("-", "\\textminus{}") + "}", s)
    parts = re.split(r"(\$[^$]*\$)", s)
    for i, part in enumerate(parts):
        if not part.startswith("$"):
            for k, v in TEXT_MAP.items():
                part = part.replace(k, v)
            parts[i] = part
        else:
            for k, v in MATH_MAP.items():
                part = part.replace(k, v)
            parts[i] = part
    s = "".join(parts)
    for i, c in enumerate(code):
        s = s.replace(f"@@CODE{i}@@", "\\texttt{" + c.replace("_", "\\_").replace("%", "\\%") + "}")
    return s


def md_table_to_tex(md, spec=None):
    """A Markdown pipe table -> a booktabs tabular (column alignment from the Markdown rule line)."""
    rows = [r.strip() for r in md.strip().splitlines()]
    cells = lambda r: [c.strip() for c in r.strip("|").split("|")]  # noqa: E731
    head, rule, body = cells(rows[0]), cells(rows[1]), [cells(r) for r in rows[2:]]
    if spec is None:
        spec = "".join("r" if c.endswith(":") and not c.startswith(":") else "l" for c in rule)
    line = lambda cs: " & ".join(tex_inline(c) for c in cs) + " \\\\"  # noqa: E731

    def head_cell(c, a):
        # long headings break into two lines at the space nearest the middle
        words = c.split(" ")
        if len(c) <= 11 or len(words) < 2:
            return tex_inline(c)
        k = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(c) / 2))
        return ("\\makecell[" + ("r" if a == "r" else "l") + "b]{" + tex_inline(" ".join(words[:k]))
                + " \\\\ " + tex_inline(" ".join(words[k:])) + "}")
    aligns = [c for c in spec if c in "lrcp"]
    hl = " & ".join(head_cell(c, aligns[i] if i < len(aligns) else "l") for i, c in enumerate(head)) + " \\\\"
    return "\n".join(["\\begin{tabular}{" + spec + "}", "\\toprule", hl, "\\midrule",
                      *[line(r) for r in body], "\\bottomrule", "\\end{tabular}"])


# --- appendix: tables and configuration values, all from config, predictions or results ---
def pipe(header, rows, align, widths=None):
    """Markdown pipe table; align is a string of 'l'/'r' per column; widths (dash counts) set
    relative column widths in the DOCX (default: equal)."""
    widths = widths or [6] * len(align)
    sep = "|" + "|".join((":" + "-" * w) if a == "l" else ("-" * w + ":") for a, w in zip(align, widths)) + "|"
    return "\n".join(["| " + " | ".join(header) + " |", sep] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def exploratory(V, T):
    """Exploratory sensitivity analyses added after the main study (step 3, section 11)."""
    inf = pd.read_csv(R2 / "inference_sensitivity.csv")
    boot = pd.read_csv(R2 / "bootstrap.csv")[["model", "comparison", "ci_low", "ci_high"]]
    inf = inf.merge(boot, on=["model", "comparison"])
    excl = lambda lo, hi: (lo > 0) | (hi < 0)  # noqa: E731
    V["perm_reps"] = f"{C.PERM_REPS:,}"
    V["perm_seed"], V["block_seed"], V["boot_reps"] = str(C.PERM_SEED), str(C.BLOCK_SEED), f"{C.BOOT_REPS:,}"
    V["n_comp_family"] = str(len(inf))
    V["n_holm_reject"] = str(int(inf.holm_reject.sum()))
    V["n_excl_row"] = str(int(excl(inf.ci_low, inf.ci_high).sum()))
    for mins in C.BLOCK_MINUTES:
        V[f"n_excl_block{mins}"] = str(int(excl(inf[f"block{mins}_ci_low"], inf[f"block{mins}_ci_high"]).sum()))
        bl = [int(x) for v in inf[f"block{mins}_blocks"] for x in str(v).split(";")]
        V[f"block{mins}_nmin"], V[f"block{mins}_nmax"] = str(min(bl)), str(max(bl))
    V["block_min_lo"], V["block_min_hi"] = str(min(C.BLOCK_MINUTES)), str(max(C.BLOCK_MINUTES))
    ii = inf.set_index(["model", "comparison"])
    for m in C.MODELS:
        r = ii.loc[(m, "theory_cal-default")]
        V[f"perm_{m}_td"] = f"{r.p_signflip:.3f}"
        V[f"holm_{m}_td"] = f"{r.p_holm:.3f}"
    # sentence listing the comparisons that survive Holm (generated, not typed)
    long = {"theory_cal": "the cost-derived threshold", "cost": "the searched cost threshold", "default": "the default",
            "f1": "the F1-tuned threshold", "bayes_cal": "the transaction-value rule",
            "bayes_raw": "the transaction-value rule on raw scores"}
    rej = inf[inf.holm_reject]
    assert (rej.observed > 0).all()                       # every surviving comparison: A more costly
    groups = {}
    for x in rej.itertuples():
        a, b = x.comparison.split("-")
        groups.setdefault((a, ML[x.model].lower()), []).append(long[b])
    parts = [f"{long[a]} against {' and '.join(bs)} ({mm})" for (a, mm), bs in groups.items()]
    V["holm_list"] = "; ".join(parts)
    V["n_holm_search"] = str(int((rej.comparison.str.split("-").str[0] == "cost").sum()))
    disagree = inf[(inf.ci_high < 0) | (inf.ci_low > 0)]
    disagree = disagree[disagree.p_signflip >= 0.05]
    assert list(zip(disagree.model, disagree.comparison)) == [("rf", "theory_cal-default")]
    r = ii.loc[("rf", "theory_cal-default")]
    V["block30_rf_td_ci"] = ci(r.block30_ci_low, r.block30_ci_high)
    names = {"theory_cal": "Cost-derived", "cost": "Searched cost", "default": "Default", "f1": "F1-tuned",
             "bayes_cal": "Value rule", "bayes_raw": "Value rule (raw)"}
    rows = [[MS[x.model], " − ".join(names[k] for k in x.comparison.split("-")), eur(x.observed, True),
             ci(x.ci_low, x.ci_high), ci(x.block10_ci_low, x.block10_ci_high), ci(x.block30_ci_low, x.block30_ci_high),
             f"{x.p_signflip:.3f}", f"{x.p_holm:.3f}"] for x in inf.itertuples()]
    T["app_inference"] = pipe(["Model", "Comparison A − B", "A − B", "Row bootstrap",
                               f"Block {C.BLOCK_MINUTES[0]} min", f"Block {C.BLOCK_MINUTES[1]} min",
                               "p", "Holm p"], rows, "llrrrrrr", [8, 21, 7, 14, 14, 14, 7, 7])

    hy = pd.read_csv(R2 / "hybrid_policy.csv").set_index(["model", "policy"])
    lab = {"bayes_cal": "Value rule", "theory_cal": "Cost-derived", "hybrid": "Hybrid"}
    rows = []
    for m in C.MODELS:
        for k in ("bayes_cal", "theory_cal", "hybrid"):
            r = hy.loc[(m, k)]
            d = "—" if k != "hybrid" else eur(r.minus_bayes_cal, True)
            rows.append([MS[m], lab[k], eur(r.total_eur), d, str(int(r.small_frauds_caught)),
                         str(int(r.legit_ge1000_flagged)), str(int(r.alerts))])
    T["hybrid"] = pipe(["Model", "Rule", "Cost (EUR)", "vs value rule", "Frauds < 10", "Legit. ≥ 1,000", "Alerts"],
                       rows, "llrrrrr")
    h, a_, t_ = hy.loc[("lr", "hybrid")], hy.loc[("lr", "bayes_cal")], hy.loc[("lr", "theory_cal")]
    V.update(hy_lr_cost=eur(h.total_eur), hy_lr_extra=eur(h.minus_bayes_cal),
             hy_lr_extra_ci=ci(h.minus_bayes_cal_lo, h.minus_bayes_cal_hi),
             hy_lr_extra_pct=pct(100 * h.minus_bayes_cal / a_.total_eur, 0),
             hy_lr_small=str(int(h.small_frauds_caught)), hy_lr_top=str(int(h.legit_ge1000_flagged)),
             hy_lr_alerts=str(int(h.alerts)), hy_lr_amt_alerts=str(int(a_.alerts)),
             hy_lr_vs_elkan=eur(h.minus_theory_cal, True), hy_lr_vs_elkan_ci=ci(h.minus_theory_cal_lo, h.minus_theory_cal_hi),
             hy_lr_elkan_alerts=str(int(t_.alerts)), hy_lr_elkan_top=str(int(t_.legit_ge1000_flagged)),
             hy_lr_per_small=eur(h.minus_bayes_cal / (h.small_frauds_caught - a_.small_frauds_caught)))
    for m in C.MODELS:                                     # "the same pattern held for RF and GB"
        h_, t_m = hy.loc[(m, "hybrid")], hy.loc[(m, "theory_cal")]
        assert h_.small_frauds_caught == t_m.small_frauds_caught
        assert h_.legit_ge1000_flagged > t_m.legit_ge1000_flagged and h_.alerts > t_m.alerts
    ext = [hy.loc[(m, "hybrid")].minus_bayes_cal for m in C.MODELS]
    V["hy_extra_min"], V["hy_extra_max"] = eur(min(ext)), eur(max(ext))


def appendix(V, T, z, base, cal):
    import importlib.metadata as md
    import platform
    from fraudcost.costs import breakdown
    from fraudcost.policies import Platt, decide_fold, elkan_threshold
    from fraudcost.evaluation import capacity_flags

    PL = {"default": "Default 0.5", "f1": "F1-tuned", "cost": "Searched cost", "bayes_raw": "Value rule, raw",
          "bayes_cal": "Value rule", "theory_cal": "Cost-derived"}
    y, amt = z["y"].astype(bool), z["amount"]
    # configuration values ------------------------------------------------------------
    V.update(cfg_lr_C=str(C.LR_PARAMS["C"]), cfg_lr_iter=f"{C.LR_PARAMS['max_iter']:,}",
             cfg_rf_trees=str(C.RF_PARAMS["n_estimators"]), cfg_rf_leaf=str(C.RF_PARAMS["min_samples_leaf"]),
             cfg_seed=str(C.RF_PARAMS["random_state"]), cfg_gb_lr=str(C.GB_PARAMS["learning_rate"]),
             cfg_gb_iter=str(C.GB_PARAMS["max_iter"]), cfg_gb_l2=str(C.GB_PARAMS["l2_regularization"]),
             cfg_platt_C="10" + str(int(np.log10(C.PLATT_PARAMS["C"]))).translate(str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")),
             cfg_platt_iter=f"{C.PLATT_PARAMS['max_iter']:,}", cfg_clip="10" + str(int(np.log10(C.PLATT_CLIP))).translate(str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")),
             cfg_boot_reps=f"{C.BOOT_REPS:,}", cfg_boot_seed=str(C.BOOT_SEED),
             cfg_stab_reps=str(C.STAB_REPS), cfg_stab_seed=str(C.STAB_SEED),
             cfg_plateau=pct(100 * C.PLATEAU_TOL, 0), cfg_default=str(C.DEFAULT_THRESHOLD),
             cfg_grid_n=str(len(C.THRESHOLD_GRID)), cfg_grid_lo=f"{C.THRESHOLD_GRID.min():g}",
             cfg_grid_hi=f"{C.THRESHOLD_GRID.max():g}",
             cfg_bins=", ".join(f"{b:g}" for b in C.CAL_BINS),
             cfg_bands=", ".join(f"{b:,.0f}" for b in C.AMOUNT_BANDS[:-1]),
             cfg_budget=", ".join(pct(100 * f, 0) for f in C.BUDGET_FRACTIONS),
             cfg_friction=", ".join(f"{v:g}" for v in C.SENS_FRICTION),
             cfg_share=", ".join(f"{v:g}" for v in C.SENS_SHARE),
             cfg_review=", ".join(f"{v:g}" for v in C.SENS_REVIEW),
             cfg_effects=", ".join(f"{v:g}" for v in C.EFFECTS),
             ver_python=platform.python_version(),
             **{f"ver_{k.replace('-', '_')}": md.version(k) for k in
                ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "python-docx")})
    try:
        import hashlib
        V["data_sha"] = hashlib.sha256(C.DATA_CSV.read_bytes()).hexdigest()
        V["data_bytes"] = f"{C.DATA_CSV.stat().st_size:,}"
    except FileNotFoundError:
        V["data_sha"], V["data_bytes"] = "(dataset not present)", "n/a"
    import hashlib
    V["pred_sha"] = hashlib.sha256(C.PREDICTIONS.read_bytes()).hexdigest()
    m_ = re.search(r"in (\d+)s", (R1 / "train_log.txt").read_text())
    V["train_seconds"] = m_.group(1) if m_ else "n/a"
    try:
        raw = pd.read_csv(C.DATA_CSV)
        from fraudcost.data import load_sorted
        srt = load_sorted()
        key = pd.util.hash_pandas_object(srt, index=False)
        cross = 0
        for i in range(len(C.FOLDS)):
            te = z[f"test_idx_{i}"]
            cross += int(key.iloc[te].isin(set(key.iloc[:te[0]])).sum())
        V.update(data_cols=str(raw.shape[1]), data_missing=str(int(raw.isna().sum().sum())),
                 data_dups=f"{int(raw.duplicated().sum()):,}", data_dup_frauds=str(int(raw[raw.duplicated()].Class.sum())),
                 data_dup_cross=str(cross), data_time_ties=f"{int(raw.Time.duplicated().sum()):,}",
                 data_hours=num(raw.Time.max() / 3600, 1), data_zero_amt=f"{int((raw.Amount == 0).sum()):,}")
    except FileNotFoundError:
        for k in ("data_cols", "data_missing", "data_dups", "data_dup_frauds", "data_dup_cross", "data_time_ties",
                  "data_hours", "data_zero_amt"):
            V[k] = "n/a"

    # splits, per-fold quantities and per-fold outcomes --------------------------------
    split_rows, fold_rows, conf = [], [], {}
    abar = []
    clip_qa, clip_flagged, clip_cap_n, clip_cap_same = [], 0, 0, 0
    for i in range(len(C.FOLDS)):
        te_end = int(z[f"train_end_{i}"])
        va, te = z[f"val_idx_{i}"], z[f"test_idx_{i}"]
        split_rows.append([i + 1, f"0–{te_end - 1:,}", f"{te_end:,} ({int(y[:te_end].sum())})",
                           f"{va[0]:,}–{va[-1]:,}", f"{len(va):,} ({int(y[va].sum())})",
                           f"{te[0]:,}–{te[-1]:,}", f"{len(te):,} ({int(y[te].sum())})"])
        a_bar = float(amt[:te_end][y[:te_end]].mean())
        abar.append(a_bar)
        row = [i + 1, num(a_bar, 2), num(elkan_threshold(a_bar), 4), pct(100 * y[:te_end].mean(), 3)]
        for m in C.MODELS:
            pl = Platt().fit(z[f"{m}_val_{i}"], y[va])
            flags, th, _ = decide_fold(z[f"{m}_val_{i}"], y[va], amt[va], z[f"{m}_test_{i}"], amt[te], a_bar, platt=pl)
            row += [f"{th['f1']:.3g} / {th['cost']:.3g}", f"{num(pl.lr_.intercept_[0], 2)} / {num(pl.lr_.coef_[0, 0], 2)}"]
            for p, f in flags.items():
                b = breakdown(f, y[te], amt[te])
                conf[(m, p, i)] = b
            # clipping check: scores outside [clip, 1 - clip] tie after the logit clip
            p_te = z[f"{m}_test_{i}"]
            clipped = (p_te < C.PLATT_CLIP) | (p_te > 1 - C.PLATT_CLIP)
            q_te = pl.transform(p_te)
            if clipped.any():
                clip_qa.append(float((q_te[clipped] * amt[te][clipped]).max()))
            clip_flagged += int(sum((f & clipped).sum() for f in flags.values()))
            vflags, _, _ = decide_fold(z[f"{m}_val_{i}"], y[va], amt[va], z[f"{m}_val_{i}"], amt[va], a_bar, platt=pl)
            for basis in C.CAPACITY_BASES:
                n_val = int(vflags[basis].sum())
                for frac in C.BUDGET_FRACTIONS:
                    k = int(round(frac * n_val))
                    by_q = np.zeros(len(p_te), dtype=bool)
                    by_q[np.argsort(-q_te, kind="stable")[:k]] = True
                    clip_cap_n += 1
                    clip_cap_same += int((capacity_flags(p_te, q_te, amt[te], k, "probability") == by_q).all())
                    for rank in C.RANKINGS:
                        clip_flagged += int((capacity_flags(p_te, q_te, amt[te], k, rank) & clipped).sum())
        fold_rows.append(row)
    V.update(abar_min=eur(min(abar)), abar_max=eur(max(abar)))
    V.update(clip_qa_max=f"{np.ceil(max(clip_qa) * 100) / 100:.2f}", clip_flagged=str(clip_flagged),
             clip_cap_n=str(clip_cap_n), clip_cap_same=str(clip_cap_same))
    T["app_splits"] = pipe(["Fold", "Training rows", "Training n (frauds)", "Validation rows", "Validation n (frauds)",
                            "Test rows", "Test n (frauds)"], split_rows, "lrrrrrr",
                           [6, 12, 13, 16, 11, 16, 11])
    T["app_folds"] = pipe(["Fold", "Ā (EUR)", "t\\*", "Training fraud rate"]
                          + [h for m in C.MODELS for h in (f"{MS[m]} F1\u00a0/\u00a0cost", f"{MS[m]} a\u00a0/\u00a0b")],
                          fold_rows, "r" * 10, [6, 7, 7, 9, 11, 11, 11, 11, 11, 11])
    rows = []
    for m in C.MODELS:
        for p in C.POLICIES:
            cells = [f"{conf[(m, p, i)]['tp']}/{conf[(m, p, i)]['fp']}/{conf[(m, p, i)]['fn']} · {eur(conf[(m, p, i)]['total_eur'])}"
                     for i in range(len(C.FOLDS))]
            rows.append([MS[m], PL[p], *cells, eur(base.set_index(["model", "policy"]).loc[(m, p), "total_eur"])])
    T["app_confusion"] = pipe(["Model", "Rule", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Pooled (EUR)"], rows, "llrrrrr",
                              [6, 14, 12, 12, 12, 12, 8])
    V["app_conf_check"] = str(all(abs(sum(conf[(m, p, i)]["total_eur"] for i in range(4))
                                      - base.set_index(["model", "policy"]).loc[(m, p), "total_eur"]) < 0.01
                                  for m in C.MODELS for p in C.POLICIES))

    # calibration ---------------------------------------------------------------------
    rel = pd.read_csv(R2 / "reliability.csv")
    rows = []
    for (m, s), g in rel.groupby(["model", "scores"], sort=False):
        for _, r in g.iterrows():
            rows.append([MS[m], "raw" if s == "raw" else "Platt", f"{r.bin_low:g}–{r.bin_high:g}", f"{int(r.n):,}",
                         int(r.frauds), "—" if pd.isna(r.mean_predicted) else pct(100 * r.mean_predicted, 2),
                         "—" if pd.isna(r.observed_rate) else pct(100 * r.observed_rate, 2)])
    T["app_reliability"] = pipe(["Model", "Scores", "Predicted p bin", "Transactions", "Frauds", "Mean predicted",
                                 "Observed rate"], rows, "llrrrrr")
    rows = [[MS[m], "raw" if s == "raw" else "Platt", f"{r.brier * 1e4:.2f}", f"{r.brier_ref * 1e4:.2f}",
             num(r.brier_skill, 3), num(r.log_loss, 4),
             *(["n/a¹", "n/a¹"] if (m, s) == ("rf", "raw") else [num(r.cal_intercept, 2), num(r.cal_slope, 2)]),
             pct(100 * r.mean_p, 3), pct(100 * r.fraud_rate, 3)] for (m, s), r in cal.iterrows()]
    T["app_calibration"] = pipe(["Model", "Scores", "Brier ×10⁴", "Reference ×10⁴", "Skill", "Log loss", "Intercept",
                                 "Slope", "Mean p", "Fraud rate"], rows, "llrrrrrrrr")
    abl = pd.read_csv(R2 / "ablation.csv")
    rows = []
    for m in C.MODELS:
        for rule in abl.rule.unique():
            g = abl[(abl.model == m) & (abl.rule == rule)].set_index("scores")
            d = g.loc["cal_minus_raw"]
            rows.append([MS[m], {"elkan": "Cost-derived", "amount": "Value rule"}.get(rule, PL.get(rule, rule)),
                         eur(g.loc["raw", "total_eur"]), eur(g.loc["cal", "total_eur"]),
                         eur(d.total_eur, True), ci(d.ci_low, d.ci_high)])
    T["app_ablation"] = pipe(["Model", "Rule", "Raw scores", "Platt scores", "Platt − raw", "95% interval"], rows, "llrrrr")

    # bootstrap -------------------------------------------------------------------------
    bs = pd.read_csv(R2 / "bootstrap.csv")
    names = {"theory_cal": "Cost-derived", "cost": "Searched cost", "default": "Default", "f1": "F1-tuned",
             "bayes_cal": "Value rule", "bayes_raw": "Value rule (raw)"}
    rows = [[MS[r.model], " − ".join(names[k] for k in r.comparison.split("-")), eur(r.observed, True),
             ci(r.ci_low, r.ci_high), ", ".join(eur(getattr(r, f"fold{i}"), True) for i in range(1, 5)), f"{int(r.folds_negative)}/4"]
            for r in bs.itertuples()]
    T["app_bootstrap"] = pipe(["Model", "Comparison A − B", "Difference", "95% interval", "Per fold 1–4", "A cheaper"],
                              rows, "llrrrr", [6, 29, 8, 12, 19, 6])

    # scenarios ---------------------------------------------------------------------------
    sc = pd.read_csv(R2 / "scenarios.csv")
    piv = sc.pivot_table(index=["model", "c_friction", "share"], columns="policy", values="total")[C.POLICIES]
    rows = []
    for (m, cf, sh), r in piv.iterrows():
        best = r.idxmin()
        rows.append([MS[m], f"{cf:g}", f"{sh:g}"] + [("**" + eur(v) + "**") if p == best else eur(v) for p, v in r.items()])
    for m in C.MODELS:
        T[f"app_scenarios_{m}"] = pipe(["c~f~ (EUR)", "λ", *[PL[p] for p in C.POLICIES]],
                                       [r[1:] for r in rows if r[0] == MS[m]], "rrrrrrrr")
    rows = []
    for m in [*C.MODELS, "all"]:
        sub = piv if m == "all" else piv.loc[m]
        n = len(sub)
        best = sub.min(axis=1)
        rows.append([MS.get(m, "All"), n] + [f"{int((sub[p] < sub['default']).sum())} / {int((sub[p] == best).sum())}"
                                             for p in C.POLICIES[1:]])
    T["app_robust_counts"] = pipe(["Model", "Scenarios", *[PL[p] for p in C.POLICIES[1:]]], rows, "lrrrrrr")

    # review cost, effectiveness, break-even ---------------------------------------------
    rv = pd.read_csv(R1 / "sensitivity_review_cost.csv")
    T["app_review"] = pipe(["c~r~ (EUR)", "Default", "Searched cost", "Cost-derived", "Reduction, search", "Reduction, cost-derived", "Search thresholds by fold"],
                           [[f"{r.c_review:g}", eur(r.default_eur), eur(r.cost_eur), eur(r.elkan_eur),
                             pct(r.saving_cost_pct, 1), pct(r.saving_elkan_pct, 1), r.thresholds.replace(";", ", ")]
                            for r in rv.itertuples()], "rrrrrrl", [7, 8, 8, 8, 8, 8, 20])
    ef = pd.read_csv(R2 / "effectiveness.csv").pivot_table(index=["model", "policy"], columns="effect", values="total")
    T["app_effect"] = pipe(["Model", "Rule", "e = 1", "e = 0.75", "e = 0.5"],
                           [[MS[m], PL[p], *(eur(ef.loc[(m, p), e]) for e in sorted(ef.columns, reverse=True))]
                            for m in C.MODELS for p in C.POLICIES], "llrrr")
    s2 = json.loads((R2 / "experiments_summary.json").read_text())["break_even"]
    rows = []
    for m in C.MODELS:
        a, b = s2[m]["default"], s2[m]["elkan"]
        rows.append([MS[m], f"{b['tp'] - a['tp']:+d}", f"{b['fp'] - a['fp']:+d}", eur(b["missed_eur"] - a["missed_eur"], True),
                     eur(b["review_eur"] - a["review_eur"], True), num(s2[m]["break_even_friction_eur"], 2)])
    T["app_breakeven"] = pipe(["Model", "Δ frauds flagged", "Δ false alarms", "Δ missed-fraud cost", "Δ review cost",
                               "Break-even c~f~ (EUR)"], rows, "lrrrrr")

    # capacity --------------------------------------------------------------------------
    cap = pd.read_csv(R2 / "capacity.csv")
    rows = []
    for r in cap.sort_values(["capacity_basis", "fraction", "model"], key=lambda s: s.map(
            {"theory_cal": 0, "cost": 1}) if s.name == "capacity_basis" else s, kind="stable").itertuples():
        rows.append(["Cost-derived" if r.capacity_basis == "theory_cal" else "Searched cost", pct(100 * r.fraction, 0), MS[r.model],
                     {"probability": "Raw score", "expected_loss": "Expected loss", "net_benefit": "Net benefit"}[r.ranking],
                     r.budget, r.alerts, r.tp, r.fp, eur(r.total_eur), eur(r.caught_value_eur)])
    c100 = cap[(cap.capacity_basis == "theory_cal") & (cap.fraction == 1.0) & (cap.ranking == "net_benefit")].set_index("model")
    for m in C.MODELS:
        V[f"cap_{m}_100_nb_used"], V[f"cap_{m}_100_budget"] = str(int(c100.loc[m, "alerts"])), str(int(c100.loc[m, "budget"]))
    T["app_capacity"] = pipe(["Budget basis", "Share", "Model", "Ranking", "Budget", "Alerts used", "TP", "FP", "Cost (EUR)",
                              "Fraud value flagged (EUR)"], rows, "lrllrrrrrr", [9, 5, 5, 12, 6, 6, 4, 4, 7, 9])

    # amount bands -------------------------------------------------------------------------
    bands = pd.read_csv(R2 / "amount_bands.csv")
    lab = lambda r: f"{r.band_low:,.0f}–{r.band_high:,.0f}" if np.isfinite(r.band_high) else f"≥ {r.band_low:,.0f}"  # noqa: E731
    hdr = [lab(r) for r in bands[(bands.model == "rf") & (bands.policy == "default")].itertuples()]
    fa, det = [], []
    for m in C.MODELS:
        for p in C.POLICIES:
            g = bands[(bands.model == m) & (bands.policy == p)]
            fa.append([MS[m], PL[p], *(f"{r.false_alarms:,} / {r.n_legit:,}" for r in g.itertuples())])
            det.append([MS[m], PL[p], *(f"{r.frauds_caught} / {r.n_fraud}" for r in g.itertuples())])
    T["app_bands_fa"] = pipe(["Model", "Rule", *hdr], fa, "llrrrrr", [6, 18, 14, 14, 14, 14, 12])
    T["app_bands_det"] = pipe(["Model", "Rule", *hdr], det, "llrrrrr", [6, 18, 14, 14, 14, 14, 12])
    # condensed band table for the appendix: the two bands the responsibility discussion uses
    key = []
    for m in C.MODELS:
        for p in C.POLICIES:
            g = bands[(bands.model == m) & (bands.policy == p)]
            top, small = g[g.band_low == g.band_low.max()].iloc[0], g[g.band_low == 0].iloc[0]
            key.append([MS[m], PL[p], f"{int(g.false_alarms.sum()):,}", f"{int(top.false_alarms):,}",
                        f"{int(g.frauds_caught.sum())}", f"{int(small.frauds_caught)}"])
    T["app_bands_key"] = pipe(["Model", "Rule", "False alarms, all", "False alarms, A\u00a0≥\u00a01,000",
                               "Flagged frauds, all", "Flagged frauds, A\u00a0<\u00a010"], key, "llrrrr", [6, 18, 14, 16, 14, 16])
    bl = bands[bands.model == "lr"].set_index(["policy", "band_low"])
    V.update(band_lr_amt_top_fa=str(int(bl.loc[("bayes_cal", 1000), "false_alarms"])),
             band_lr_amt_top_fpr=pct(bl.loc[("bayes_cal", 1000), "fpr_pct"], 1),
             band_lr_elkan_top_fa=str(int(bl.loc[("theory_cal", 1000), "false_alarms"])),
             band_lr_amt_small_tp=str(int(bl.loc[("bayes_cal", 0), "frauds_caught"])),
             band_lr_elkan_small_tp=str(int(bl.loc[("theory_cal", 0), "frauds_caught"])))


def fig_breakdown(base, path):
    """Stacked bars: estimated missed-fraud cost vs investigation and friction cost per rule (base costs)."""
    pols = [("default", "Default threshold (0.5)"), ("f1", "F1-tuned threshold"), ("cost", "Searched cost threshold"),
            ("bayes_raw", "Transaction-value rule, raw"), ("bayes_cal", "Transaction-value rule"),
            ("theory_cal", "Cost-derived threshold")]
    blue, orange, gap = "#257de0", "#f47230", "#ffffff"      # categorical slots 1-2 (validated), white surface
    b = base.set_index(["model", "policy"])
    xmax = max(b.total_eur) * 1.18
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    for ax, m in zip(axes, C.MODELS):
        for i, (k, _) in enumerate(pols):
            r = b.loc[(m, k)]
            inv = r.review_eur + r.friction_eur
            ax.barh(i, r.missed_eur, height=0.62, color=blue, edgecolor=gap, linewidth=1.0)
            ax.barh(i, inv, left=r.missed_eur, height=0.62, color=orange, edgecolor=gap, linewidth=1.0)
            ax.text(r.total_eur + xmax * 0.02, i, f"{r.total_eur:,.0f}", va="center", fontsize=6.5, color=C.DARK)
        ax.set_title(ML[m], fontsize=8, color=C.DARK)
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels([p[1] for p in pols], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.tick_params(labelsize=7, colors=C.DARK)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    handles = [matplotlib.patches.Patch(color=blue, label="Missed fraud"),
               matplotlib.patches.Patch(color=orange, label="Investigation and customer friction")]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.supxlabel("Estimated cost on the four test windows, EUR (base costs; label = total)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=C.DPI)
    plt.close(fig)


def fig_stability(stab, path):
    pols = [("cost", "Searched cost threshold"), ("f1", "F1-tuned threshold"), ("elkan", "Cost-derived threshold"),
            ("bayes_cal", "Transaction-value rule")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95), sharey=True)   # full IEEE page width
    for ax, m in zip(axes, C.MODELS):
        for i, (k, lab) in enumerate(pols):
            r = stab.loc[(m, k)]
            col = C.ACCENT if k == "elkan" else C.GREY
            ax.plot([r.p10_eur, r.p90_eur], [i, i], color=col, lw=4, alpha=0.45, solid_capstyle="butt")
            ax.plot(r.mean_eur, i, "o", color=col, ms=4)
        ax.set_title(ML[m], fontsize=8, color=C.DARK)
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels([p[1] for p in pols], fontsize=7)
        ax.invert_yaxis()
        ax.tick_params(labelsize=7, colors=C.DARK)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    fig.supxlabel("Pooled test cost, EUR (dot = mean, bar = 10th–90th percentile over 200 validation resamples)",
                  fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=C.DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
