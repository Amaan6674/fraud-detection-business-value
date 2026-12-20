"""Step 2: cost analysis from results/predictions.npz (no retraining).

Writes model_performance.csv, policy_results.csv, sensitivity.csv,
sensitivity_review_cost.csv, alert_budget.csv and summary.json to results/,
and Figure 1 to results/figures/.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fraudcost import config as C
from fraudcost.costs import breakdown, row_cost
from fraudcost.plots import fig_cost_curve
from fraudcost.policies import Platt, decide_fold
from fraudcost.stats import paired_bootstrap

N_FOLDS = len(C.FOLDS)


def load():
    z = np.load(C.PREDICTIONS)
    y, amount = z["y"], z["amount"]
    folds = []
    for i in range(N_FOLDS):
        te, va, train_end = z[f"test_idx_{i}"], z[f"val_idx_{i}"], int(z[f"train_end_{i}"])
        tr_fraud = amount[:train_end][y[:train_end] == 1]
        f = {"val": va, "test": te, "train_end": train_end, "mean_train_fraud": float(tr_fraud.mean()),
             "y_val": y[va], "a_val": amount[va], "y_test": y[te], "a_test": amount[te]}
        for m in C.MODELS:
            f[f"{m}_val"] = z[f"{m}_val_{i}"]
            f[f"{m}_test"] = z[f"{m}_test_{i}"]
        folds.append(f)
    return y, amount, folds


def run_policies(folds, m, platts, **costs):
    """Pooled test flags per policy, per-fold thresholds and calibrated test scores."""
    flags = {p: [] for p in C.POLICIES}
    thr, qs = [], []
    for f, pl in zip(folds, platts):
        fl, t, q = decide_fold(f[f"{m}_val"], f["y_val"], f["a_val"], f[f"{m}_test"], f["a_test"],
                               f["mean_train_fraud"], platt=pl, **costs)
        for p in C.POLICIES:
            flags[p].append(fl[p])
        thr.append(t)
        qs.append(q)
    return flags, thr, qs


def pooled_total(flag_list, y_t, a_t, **costs):
    return float(row_cost(np.concatenate(flag_list), y_t, a_t, **costs).sum())


def main():
    y, amount, folds = load()
    y_t = np.concatenate([f["y_test"] for f in folds])
    a_t = np.concatenate([f["a_test"] for f in folds])
    window = np.concatenate([np.full(len(f["test"]), i) for i, f in enumerate(folds)])
    no_model = float(a_t[y_t == 1].sum())

    # --- ranking quality and calibration ---------------------------------------
    platts = {m: [Platt().fit(f[f"{m}_val"], f["y_val"]) for f in folds] for m in C.MODELS}
    perf = []
    for m in C.MODELS:
        roc = [roc_auc_score(f["y_test"], f[f"{m}_test"]) for f in folds]
        pr = [average_precision_score(f["y_test"], f[f"{m}_test"]) for f in folds]
        b_raw = [brier_score_loss(f["y_test"], f[f"{m}_test"]) for f in folds]
        b_cal = [brier_score_loss(f["y_test"], pl.transform(f[f"{m}_test"]))
                 for f, pl in zip(folds, platts[m])]
        perf.append({"model": m, "roc_auc_mean": np.mean(roc), "pr_auc_mean": np.mean(pr),
                     "pr_auc_min": np.min(pr), "pr_auc_max": np.max(pr),
                     "brier_raw": np.mean(b_raw), "brier_cal": np.mean(b_cal)})
    pd.DataFrame(perf).to_csv(C.RESULTS / "model_performance.csv", index=False, float_format="%.6f")

    # --- six policies, base costs ------------------------------------------------
    rows, thresholds, flags_all, qs_all = [], {}, {}, {}
    for m in C.MODELS:
        flags, thr, qs = run_policies(folds, m, platts[m])
        flags_all[m], qs_all[m] = flags, qs
        thresholds[m] = {k: [t[k] for t in thr] for k in ("f1", "cost", "theory_cal")}
        for p in C.POLICIES:
            b = breakdown(np.concatenate(flags[p]), y_t, a_t)
            per_fold = [breakdown(fl, f["y_test"], f["a_test"])["total_eur"]
                        for fl, f in zip(flags[p], folds)]
            rows.append({"model": m, "policy": p, **b,
                         "saving_vs_no_model_pct": 100 * (1 - b["total_eur"] / no_model),
                         "cost_per_fold": ";".join(f"{v:.2f}" for v in per_fold)})
    res = pd.DataFrame(rows)
    res.to_csv(C.RESULTS / "policy_results.csv", index=False, float_format="%.4f")
    tot = res.pivot(index="policy", columns="model", values="total_eur")
    best = tot.loc["cost"].idxmin()
    print(tot.loc[C.POLICIES, C.MODELS].round(2).to_string())
    print(f"best model under 'cost': {best}")

    # --- bootstrap -------------------------------------------------------------
    boot = {}
    for m in C.MODELS:
        boot[m] = {}
        for a, b in C.COMPARISONS:
            diff = (row_cost(np.concatenate(flags_all[m][a]), y_t, a_t)
                    - row_cost(np.concatenate(flags_all[m][b]), y_t, a_t))
            boot[m][f"{a}-{b}"] = paired_bootstrap(diff, window)

    # --- sensitivity (best model) -------------------------------------------------
    def scenario(**costs):
        fl, thr, _ = run_policies(folds, best, platts[best], **costs)
        d = pooled_total(fl["default"], y_t, a_t, **costs)
        c = pooled_total(fl["cost"], y_t, a_t, **costs)
        e = pooled_total(fl["theory_cal"], y_t, a_t, **costs)
        return {"default_eur": d, "cost_eur": c, "elkan_eur": e,
                "saving_cost_pct": 100 * (1 - c / d), "saving_elkan_pct": 100 * (1 - e / d),
                "median_threshold": float(np.median([t["cost"] for t in thr])),
                "thresholds": ";".join(f"{t['cost']:.3f}" for t in thr)}

    sens = pd.DataFrame([{"c_friction": cf, "share": sh, **scenario(c_friction=cf, share=sh)}
                         for cf in C.SENS_FRICTION for sh in C.SENS_SHARE])
    sens.to_csv(C.RESULTS / "sensitivity.csv", index=False, float_format="%.4f")
    sens_r = pd.DataFrame([{"c_review": cr, **scenario(c_review=cr)} for cr in C.SENS_REVIEW])
    sens_r.to_csv(C.RESULTS / "sensitivity_review_cost.csv", index=False, float_format="%.4f")

    # --- alert budget (best model) ------------------------------------------------
    budget = []
    for frac in C.BUDGET_FRACTIONS:
        for rank in ("probability", "expected_loss"):
            fl_all, k_tot = [], 0
            for i, f in enumerate(folds):
                k = int(round(int(flags_all[best]["cost"][i].sum()) * frac))
                score = f[f"{best}_test"] if rank == "probability" else qs_all[best][i] * f["a_test"]
                fl = np.zeros(len(score), dtype=bool)
                fl[np.argsort(-score, kind="stable")[:k]] = True
                fl_all.append(fl)
                k_tot += k
            b = breakdown(np.concatenate(fl_all), y_t, a_t)
            budget.append({"capacity": frac, "ranking": rank, "alerts": k_tot, "tp": b["tp"],
                           "caught_value_eur": b["caught_value_eur"], "total_eur": b["total_eur"]})
    pd.DataFrame(budget).to_csv(C.RESULTS / "alert_budget.csv", index=False, float_format="%.4f")

    # --- figure 1: global threshold on pooled test scores (best model) --------------
    p_t = np.concatenate([f[f"{best}_test"] for f in folds])
    grid = C.THRESHOLD_GRID[(C.THRESHOLD_GRID >= C.FIG1_XLIM[0]) & (C.THRESHOLD_GRID <= C.FIG1_XLIM[1])]
    curve = {"t": grid, "missed": [], "review_friction": [], "total": []}
    for t in grid:
        b = breakdown(p_t >= t, y_t, a_t)
        curve["missed"].append(b["missed_eur"])
        curve["review_friction"].append(b["review_eur"] + b["friction_eur"])
        curve["total"].append(b["total_eur"])
    curve = {k: np.asarray(v) for k, v in curve.items()}
    i_min = int(np.argmin(curve["total"]))
    default_total = breakdown(p_t >= C.DEFAULT_THRESHOLD, y_t, a_t)["total_eur"]
    band = (min(thresholds[best]["cost"]), max(thresholds[best]["cost"]))
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig_cost_curve(curve, no_model, default_total, band, C.FIGURES / "figure1_cost_curve.pdf")

    # --- summary -------------------------------------------------------------------
    summary = {
        "dataset": {"rows": int(len(y)), "frauds": int(y.sum()),
                    "test_rows": int(len(y_t)), "test_frauds": int(y_t.sum()),
                    "test_fraud_value_eur": no_model,
                    "mean_legit_amount_eur": float(amount[y == 0].mean()),
                    "mean_fraud_amount_eur": float(amount[y == 1].mean())},
        "folds": [{"val_frauds": int(f["y_val"].sum()), "test_frauds": int(f["y_test"].sum()),
                   "test_fraud_value_eur": float(f["a_test"][f["y_test"] == 1].sum()),
                   "mean_train_fraud_amount_eur": f["mean_train_fraud"]} for f in folds],
        "thresholds": thresholds,
        "best_model": best,
        "best_model_label": C.MODEL_LABELS[best],
        "bootstrap": boot,
        "figure1": {"model": best, "default_total_eur": default_total,
                    "min_total_eur": float(curve["total"][i_min]),
                    "min_threshold": float(grid[i_min]), "band": list(band)},
        "threshold_grid_size": int(len(C.THRESHOLD_GRID)),
    }
    (C.RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote results/")


if __name__ == "__main__":
    main()
