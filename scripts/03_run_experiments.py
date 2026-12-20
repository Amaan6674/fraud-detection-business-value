"""Step 3: further experiments from results/predictions.npz (no retraining).

Calibration, ablation, bootstrap, validation resampling, cost scenarios, robustness,
prevention effectiveness, break-even, alert budgets and amount bands; writes CSV/JSON
files to results/experiments/.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from fraudcost import config as C
from fraudcost.costs import breakdown, row_cost
from fraudcost.policies import Platt, decide_fold
from fraudcost.evaluation import (ablation_flags, band_table, break_even_friction,
                                calibration_stats, capacity_flags, reliability_table,
                                robustness, stability)
from fraudcost.stats import paired_bootstrap

OUT = C.RESULTS_EXP
N_FOLDS = len(C.FOLDS)


def load():
    z = np.load(C.PREDICTIONS)
    y, amount = z["y"], z["amount"]
    folds = []
    for i in range(N_FOLDS):
        te, va, tr_end = z[f"test_idx_{i}"], z[f"val_idx_{i}"], int(z[f"train_end_{i}"])
        f = {"val": va, "test": te, "train_end": tr_end,
             "mean_train_fraud": float(amount[:tr_end][y[:tr_end] == 1].mean()),
             "train_rate": float(y[:tr_end].mean()),
             "y_val": y[va], "a_val": amount[va], "y_test": y[te], "a_test": amount[te]}
        for m in C.MODELS:
            f[f"{m}_val"], f[f"{m}_test"] = z[f"{m}_val_{i}"], z[f"{m}_test_{i}"]
        folds.append(f)
    return y, amount, folds


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(C.PREDICTIONS.read_bytes()).hexdigest()
    y, amount, folds = load()
    y_t = np.concatenate([f["y_test"] for f in folds])
    a_t = np.concatenate([f["a_test"] for f in folds])
    window = np.concatenate([np.full(len(f["test"]), i) for i, f in enumerate(folds)])
    no_model = float(a_t[y_t == 1].sum())
    platts = {m: [Platt().fit(f[f"{m}_val"], f["y_val"]) for f in folds] for m in C.MODELS}
    cat = lambda xs: np.concatenate(xs)  # noqa: E731
    summary = {"predictions_sha256": sha, "no_model_eur": no_model}

    # 1. base policies, per fold and pooled (as in step 2, re-derived here) ----------------
    base, base_flags, q_test = [], {}, {}
    for m in C.MODELS:
        fl = {p: [] for p in C.POLICIES}
        q_test[m] = []
        for f, pl in zip(folds, platts[m]):
            d, thr, q = decide_fold(f[f"{m}_val"], f["y_val"], f["a_val"], f[f"{m}_test"],
                                    f["a_test"], f["mean_train_fraud"], platt=pl)
            for p in C.POLICIES:
                fl[p].append(d[p])
            q_test[m].append(q)
        base_flags[m] = fl
        for p in C.POLICIES:
            b = breakdown(cat(fl[p]), y_t, a_t)
            row = {"model": m, "policy": p, **b}
            for i, f in enumerate(folds):
                row[f"fold{i + 1}_eur"] = breakdown(fl[p][i], f["y_test"], f["a_test"])["total_eur"]
            base.append(row)
    base = pd.DataFrame(base)
    base.to_csv(OUT / "base_policies.csv", index=False, float_format="%.4f")
    tot = base.pivot(index="policy", columns="model", values="total_eur")

    # 2. calibration diagnostics -----------------------------------------------------
    cal_rows, rel_rows = [], []
    prior = cat([np.full(len(f["test"]), f["train_rate"]) for f in folds])
    for m in C.MODELS:
        p_raw = cat([f[f"{m}_test"] for f in folds])
        p_cal = cat(q_test[m])
        for tag, p in (("raw", p_raw), ("platt", p_cal)):
            cal_rows.append({"model": m, "scores": tag, **calibration_stats(p, y_t, prior)})
            for r in reliability_table(p, y_t):
                rel_rows.append({"model": m, "scores": tag, **r})
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration.csv", index=False, float_format="%.6g")
    pd.DataFrame(rel_rows).to_csv(OUT / "reliability.csv", index=False, float_format="%.6g")

    # mechanism check: RF amount rule on calibrated scores, false alarms with raw p == 0
    zero = {}
    for m in C.MODELS:
        p_raw = cat([f[f"{m}_test"] for f in folds])
        fa = cat(base_flags[m]["bayes_cal"]) & (y_t == 0)
        q0 = [float(pl.transform(np.array([0.0]))[0]) for pl in platts[m]]
        zero[m] = {"share_test_scores_exactly_zero": float((p_raw == 0).mean()),
                   "bayes_cal_false_alarms": int(fa.sum()),
                   "bayes_cal_false_alarms_with_raw_p_zero": int((fa & (p_raw == 0)).sum()),
                   "median_amount_of_those": float(np.median(a_t[fa & (p_raw == 0)]))
                   if (fa & (p_raw == 0)).any() else None,
                   "platt_value_at_raw_zero_per_fold": q0,
                   "break_even_amount_at_that_value_per_fold":
                       [(C.C_REVIEW + (1 - q) * C.C_FRICTION) / (q * C.SHARE) for q in q0]}
    summary["zero_score_mechanism"] = zero

    # 3. calibration ablation (+ paired bootstrap calibrated - raw) ----------------------
    abl = []
    for m in C.MODELS:
        per = [ablation_flags(f, m, pl) for f, pl in zip(folds, platts[m])]
        for rule in ("default", "f1", "cost", "elkan", "amount"):
            rc = {}
            for tag in ("raw", "cal"):
                flags = cat([d[(rule, tag)] for d in per])
                rc[tag] = row_cost(flags, y_t, a_t)
                b = breakdown(flags, y_t, a_t)
                abl.append({"model": m, "rule": rule, "scores": tag, **b,
                            **{f"fold{i + 1}_eur": breakdown(d[(rule, tag)], f["y_test"],
                                                             f["a_test"])["total_eur"]
                               for i, (d, f) in enumerate(zip(per, folds))}})
            bs = paired_bootstrap(rc["cal"] - rc["raw"], window)
            abl.append({"model": m, "rule": rule, "scores": "cal_minus_raw",
                        "total_eur": bs["observed"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"]})
    pd.DataFrame(abl).to_csv(OUT / "ablation.csv", index=False, float_format="%.4f")

    # 4. threshold-selection stability -------------------------------------------------
    stab_raw, stab = [], []
    for m in C.MODELS:
        for i, f in enumerate(folds):
            rows, t_oracle, c_oracle = stability(f, m)
            df = pd.DataFrame(rows)
            df.insert(0, "fold", i + 1); df.insert(0, "model", m)
            stab_raw.append(df)
            top = f["a_val"][f["y_val"] == 1]
            row = {"model": m, "fold": i + 1, "val_frauds": int(f["y_val"].sum()),
                   "val_top_fraud_share": float(top.max() / top.sum()),
                   "test_oracle_threshold": t_oracle, "test_oracle_eur": c_oracle}
            for k in ("t_cost", "t_f1", "t_plateau"):
                row[f"{k}_p10"], row[f"{k}_p50"], row[f"{k}_p90"] = np.percentile(df[k], [10, 50, 90])
            for k in ("test_cost", "test_f1", "test_plateau", "test_elkan", "test_bayes_cal"):
                row[f"{k}_mean"], row[f"{k}_sd"] = df[k].mean(), df[k].std()
                row[f"{k}_p10"], row[f"{k}_p90"] = np.percentile(df[k], [10, 90])
            stab.append(row)
    pd.concat(stab_raw).to_csv(OUT / "stability_resamples.csv", index=False, float_format="%.4f")
    stab = pd.DataFrame(stab)
    stab.to_csv(OUT / "stability.csv", index=False, float_format="%.4f")
    # pooled: expected pooled test cost per policy = sum over folds of resample means
    sr = pd.concat(stab_raw)
    pooled = sr.groupby(["model", sr.groupby(["model", "fold"]).cumcount()]).sum(numeric_only=True)
    pooled_stats = []
    for m in C.MODELS:
        d = pooled.loc[m]
        for k in ("test_cost", "test_f1", "test_plateau", "test_elkan", "test_bayes_cal"):
            pooled_stats.append({"model": m, "policy": k.replace("test_", ""),
                                 "mean_eur": d[k].mean(), "sd_eur": d[k].std(),
                                 "p10_eur": np.percentile(d[k], 10), "p90_eur": np.percentile(d[k], 90)})
    pd.DataFrame(pooled_stats).to_csv(OUT / "stability_pooled.csv", index=False, float_format="%.4f")

    # 5. operational capacity ------------------------------------------------------------
    cap = []
    for m in C.MODELS:
        for basis in C.CAPACITY_BASES:
            val_alerts = []
            for f, pl in zip(folds, platts[m]):
                d, _, _ = decide_fold(f[f"{m}_val"], f["y_val"], f["a_val"], f[f"{m}_val"],
                                      f["a_val"], f["mean_train_fraud"], platt=pl)
                val_alerts.append(int(d[basis].sum()))       # alerts the policy raises on validation
            for frac in C.BUDGET_FRACTIONS:
                for rank in C.RANKINGS:
                    fl = []
                    for f, q, n_val in zip(folds, q_test[m], val_alerts):
                        k = int(round(frac * n_val))
                        fl.append(capacity_flags(f[f"{m}_test"], q, f["a_test"], k, rank))
                    b = breakdown(cat(fl), y_t, a_t)
                    cap.append({"model": m, "capacity_basis": basis, "fraction": frac,
                                "ranking": rank, "budget": int(sum(round(frac * v) for v in val_alerts)),
                                **b})
    pd.DataFrame(cap).to_csv(OUT / "capacity.csv", index=False, float_format="%.4f")

    # 6. cross-model robustness (24 cost scenarios) + prevention effectiveness ----------
    def run(m, **costs):
        fl = {p: [] for p in C.POLICIES}; ts = []
        for f, pl in zip(folds, platts[m]):
            d, t, _ = decide_fold(f[f"{m}_val"], f["y_val"], f["a_val"], f[f"{m}_test"],
                                  f["a_test"], f["mean_train_fraud"], platt=pl, **costs)
            for p in C.POLICIES:
                fl[p].append(d[p])
            ts.append(t)
        return {p: float(row_cost(cat(fl[p]), y_t, a_t, **costs).sum()) for p in C.POLICIES}, ts

    scen = []
    for m in C.MODELS:
        for cf in C.SENS_FRICTION:
            for sh in C.SENS_SHARE:
                totals, ts = run(m, c_friction=cf, share=sh)
                for p, v in totals.items():
                    scen.append({"model": m, "c_friction": cf, "share": sh,
                                 "scenario": f"f{cf}_s{sh}", "policy": p, "total": v,
                                 "median_cost_threshold": float(np.median([t["cost"] for t in ts])),
                                 "median_elkan_threshold": float(np.median([t["theory_cal"] for t in ts]))})
    scen = pd.DataFrame(scen)
    scen.to_csv(OUT / "scenarios.csv", index=False, float_format="%.4f")
    rob = pd.concat([robustness(scen[scen.model == m]).assign(model=m) for m in C.MODELS])
    # pooled over models: a scenario is (model, costs)
    allm = scen.assign(scenario=scen.model + "_" + scen.scenario)
    rob = pd.concat([rob, robustness(allm).assign(model="all")])
    rob.to_csv(OUT / "robustness.csv", index=False, float_format="%.4f")

    eff = []
    for m in C.MODELS:
        for e in C.EFFECTS:
            totals, _ = run(m, effect=e)
            for p, v in totals.items():
                eff.append({"model": m, "effect": e, "policy": p, "total": v})
    pd.DataFrame(eff).to_csv(OUT / "effectiveness.csv", index=False, float_format="%.4f")

    # 7. amount bands (who carries the alerts) ---------------------------------------
    bands = []
    for m in C.MODELS:
        for p in C.POLICIES:
            for r in band_table(cat(base_flags[m][p]), y_t, a_t):
                bands.append({"model": m, "policy": p, **r})
    pd.DataFrame(bands).to_csv(OUT / "amount_bands.csv", index=False, float_format="%.4f")

    # 8. break-even friction for fixed policies (default -> Elkan) ------------------------
    be = {}
    for m in C.MODELS:
        bd = breakdown(cat(base_flags[m]["default"]), y_t, a_t)
        bt = breakdown(cat(base_flags[m]["theory_cal"]), y_t, a_t)
        be[m] = {"default": bd, "elkan": bt, "break_even_friction_eur": break_even_friction(bd, bt)}
    summary["break_even"] = be

    # 9. validation-only policy selection (biased: thresholds/Platt fitted on same window) -
    sel = []
    for m in C.MODELS:
        chosen, fl = [], []
        for f, pl in zip(folds, platts[m]):
            dv, _, _ = decide_fold(f[f"{m}_val"], f["y_val"], f["a_val"], f[f"{m}_val"],
                                   f["a_val"], f["mean_train_fraud"], platt=pl)
            vc = {p: float(row_cost(dv[p], f["y_val"], f["a_val"]).sum()) for p in C.POLICIES}
            best = min(vc, key=vc.get)
            dt, _, _ = decide_fold(f[f"{m}_val"], f["y_val"], f["a_val"], f[f"{m}_test"],
                                   f["a_test"], f["mean_train_fraud"], platt=pl)
            chosen.append(best); fl.append(dt[best])
        sel.append({"model": m, "chosen_per_fold": ";".join(chosen),
                    "test_total_eur": float(row_cost(cat(fl), y_t, a_t).sum()),
                    "oracle_best_policy": tot[m].idxmin(), "oracle_best_eur": float(tot[m].min()),
                    "default_eur": float(tot.loc["default", m]),
                    "elkan_eur": float(tot.loc["theory_cal", m])})
    pd.DataFrame(sel).to_csv(OUT / "policy_selection.csv", index=False, float_format="%.4f")

    # 10. bootstrap: all comparisons, pooled (same procedure as step 2) ----------------------
    boots = []
    comps = C.COMPARISONS + [("theory_cal", "cost"), ("theory_cal", "f1")]
    for m in C.MODELS:
        for a, b in comps:
            diff = row_cost(cat(base_flags[m][a]), y_t, a_t) - row_cost(cat(base_flags[m][b]), y_t, a_t)
            r = paired_bootstrap(diff, window)
            fold_obs = [float(diff[window == i].sum()) for i in range(N_FOLDS)]
            boots.append({"model": m, "comparison": f"{a}-{b}", **r,
                          **{f"fold{i + 1}": v for i, v in enumerate(fold_obs)},
                          "folds_negative": int(sum(v < 0 for v in fold_obs))})
    pd.DataFrame(boots).to_csv(OUT / "bootstrap.csv", index=False, float_format="%.4f")

    # 11. exploratory sensitivity analyses (added after the main study) -----------------
    from fraudcost.data import load_sorted
    from fraudcost.stats import block_bootstrap, holm, sign_flip_test
    df = load_sorted()
    assert np.array_equal(df["Class"].to_numpy(), y) and np.allclose(df["Amount"].to_numpy(), amount)
    time_t = df["Time"].to_numpy(dtype=float)[cat([f["test"] for f in folds])]
    inf = []
    for m in C.MODELS:
        for a, b in comps:
            diff = row_cost(cat(base_flags[m][a]), y_t, a_t) - row_cost(cat(base_flags[m][b]), y_t, a_t)
            row = {"model": m, "comparison": f"{a}-{b}", "observed": float(diff.sum()),
                   "p_signflip": sign_flip_test(diff)}
            for mins in C.BLOCK_MINUTES:
                r = block_bootstrap(diff, window, time_t, mins)
                row[f"block{mins}_ci_low"], row[f"block{mins}_ci_high"] = r["ci_low"], r["ci_high"]
                row[f"block{mins}_blocks"] = r["blocks_per_window"]
            inf.append(row)
    inf = pd.DataFrame(inf)
    inf["p_holm"], inf["holm_reject"] = holm(inf.p_signflip.to_numpy())
    inf.to_csv(OUT / "inference_sensitivity.csv", index=False, float_format="%.6g")

    hyb = []
    for m in C.MODELS:
        fl = {"bayes_cal": cat(base_flags[m]["bayes_cal"]), "theory_cal": cat(base_flags[m]["theory_cal"])}
        fl["hybrid"] = fl["bayes_cal"] | fl["theory_cal"]        # q >= min(t(A), t*): nothing tuned
        rc = {k: row_cost(v, y_t, a_t) for k, v in fl.items()}
        for k, v in fl.items():
            b = breakdown(v, y_t, a_t)
            row = {"model": m, "policy": k, **b,
                   "small_frauds_caught": int((v & (y_t == 1) & (a_t < 10)).sum()),
                   "small_frauds": int(((y_t == 1) & (a_t < 10)).sum()),
                   "legit_ge1000_flagged": int((v & (y_t == 0) & (a_t >= 1000)).sum()),
                   "legit_ge1000": int(((y_t == 0) & (a_t >= 1000)).sum())}
            if k == "hybrid":
                for ref in ("bayes_cal", "theory_cal"):
                    bs = paired_bootstrap(rc["hybrid"] - rc[ref], window)
                    row[f"minus_{ref}"], row[f"minus_{ref}_lo"], row[f"minus_{ref}_hi"] = (
                        bs["observed"], bs["ci_low"], bs["ci_high"])
            hyb.append(row)
    pd.DataFrame(hyb).to_csv(OUT / "hybrid_policy.csv", index=False, float_format="%.4f")

    summary["dataset"] = {"test_rows": int(len(y_t)), "test_frauds": int(y_t.sum()),
                          "mean_train_fraud_amount": [f["mean_train_fraud"] for f in folds],
                          "train_fraud_rate": [f["train_rate"] for f in folds]}
    (OUT / "experiments_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
