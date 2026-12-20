"""Further evaluation: calibration diagnostics, calibration ablation,
threshold-selection stability, operational capacity, cross-model robustness,
prevention effectiveness, amount-band disparities and policy selection.

All parameters are fixed in config.py."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

from . import config as C
from .costs import breakdown, row_cost
from .policies import Platt, bayes_flag, best_cost_threshold, best_f1_threshold, elkan_threshold


# --- fast weighted grid search (identical decisions to the slow search) ----------
def _suffix(x):
    """s[i] = sum of x[i:], with s[n] = 0."""
    return np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])


def grid_costs(p, y, amount, w=None, grid=C.THRESHOLD_GRID, c_review=C.C_REVIEW,
               c_friction=C.C_FRICTION, share=C.SHARE, effect=C.EFFECT):
    """Total (weighted) cost of 'flag if p >= t' for every t in grid."""
    p = np.asarray(p, float); y = np.asarray(y).astype(bool); a = np.asarray(amount, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    pass_cost = y * a * share
    flag_cost = c_review + (~y) * c_friction + y * a * share * (1 - effect)
    order = np.argsort(p, kind="stable")
    ps = p[order]
    suf = _suffix((w * (flag_cost - pass_cost))[order])
    idx = np.searchsorted(ps, grid, side="left")          # rows with p >= t are idx..n-1
    return float((w * pass_cost).sum()) + suf[idx]


def grid_f1(p, y, w=None, grid=C.THRESHOLD_GRID):
    p = np.asarray(p, float); y = np.asarray(y).astype(bool)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    order = np.argsort(p, kind="stable")
    idx = np.searchsorted(p[order], grid, side="left")
    tp = _suffix((w * y)[order])[idx]
    fp = _suffix((w * ~y)[order])[idx]
    fn = (w * y).sum() - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return f1


def plateau_threshold(costs, grid=C.THRESHOLD_GRID, tol=None):
    """Median of the grid thresholds whose cost is within tol of the minimum."""
    tol = C.PLATEAU_TOL if tol is None else tol
    near = grid[costs <= costs.min() * (1 + tol)]
    return float(np.median(near))


# --- calibration diagnostics ----------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, float), C.PLATT_CLIP, 1 - C.PLATT_CLIP)
    return np.log(p / (1 - p))


def calibration_stats(p, y, prior):
    """Brier, Brier skill score vs a constant 'prior' forecast, log loss,
    calibration intercept (logit(p) as offset) and slope."""
    p = np.asarray(p, float); y = np.asarray(y).astype(int); prior = np.asarray(prior, float)
    brier = float(np.mean((p - y) ** 2))
    brier_ref = float(np.mean((prior - y) ** 2))
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    logloss = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    lp = _logit(p)
    slope = float(LogisticRegression(C=1e6, max_iter=2000).fit(lp.reshape(-1, 1), y).coef_[0, 0])
    f = lambda a: float(np.sum(y - 1 / (1 + np.exp(-(a + lp)))))  # noqa: E731
    intercept = float(brentq(f, -20, 20))
    return {"brier": brier, "brier_ref": brier_ref, "brier_skill": 1 - brier / brier_ref,
            "log_loss": logloss, "cal_intercept": intercept, "cal_slope": slope,
            "mean_p": float(p.mean()), "fraud_rate": float(y.mean())}


def reliability_table(p, y, edges=None):
    edges = C.CAL_BINS if edges is None else edges
    p = np.asarray(p, float); y = np.asarray(y).astype(int)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        n = int(m.sum())
        rows.append({"bin_low": lo, "bin_high": hi, "n": n, "frauds": int(y[m].sum()),
                     "mean_predicted": float(p[m].mean()) if n else np.nan,
                     "observed_rate": float(y[m].mean()) if n else np.nan})
    return rows


# --- calibration ablation -------------------------------------------------------
def ablation_flags(fold, m, platt, **costs):
    """Five rules x {raw, calibrated} on one fold's test window."""
    p_val, p_test = fold[f"{m}_val"], fold[f"{m}_test"]
    q_val, q_test = platt.transform(p_val), platt.transform(p_test)
    t_star = elkan_threshold(fold["mean_train_fraud"], **costs)
    out = {}
    for tag, sv, st in (("raw", p_val, p_test), ("cal", q_val, q_test)):
        out[("default", tag)] = st >= C.DEFAULT_THRESHOLD
        out[("f1", tag)] = st >= best_f1_threshold(sv, fold["y_val"])
        out[("cost", tag)] = st >= best_cost_threshold(sv, fold["y_val"], fold["a_val"], **costs)
        out[("elkan", tag)] = st >= t_star
        out[("amount", tag)] = bayes_flag(st, fold["a_test"], **costs)
    return out


# --- threshold-selection stability ------------------------------------------------
def stability(fold, m, reps=None, seed=None, **costs):
    """Resample the validation window (rows with replacement) and re-select every
    validation-fitted quantity; evaluate the selections on the fixed test window."""
    reps = C.STAB_REPS if reps is None else reps
    rng = np.random.default_rng(C.STAB_SEED if seed is None else seed)
    p_val, y_val, a_val = fold[f"{m}_val"], fold["y_val"], fold["a_val"]
    p_te, y_te, a_te = fold[f"{m}_test"], fold["y_test"], fold["a_test"]
    G = C.THRESHOLD_GRID
    test_cost_at = grid_costs(p_te, y_te, a_te, **costs)        # test cost for each grid t
    t_star = elkan_threshold(fold["mean_train_fraud"], **costs)
    n = len(p_val)
    rows = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        vc = grid_costs(p_val, y_val, a_val, w, **costs)
        j_cost = int(np.argmin(vc))
        j_f1 = int(np.argmax(grid_f1(p_val, y_val, w)))
        t_plat = plateau_threshold(vc)
        keep = w > 0
        pl = LogisticRegression(**C.PLATT_PARAMS).fit(
            _logit(p_val[keep]).reshape(-1, 1), y_val[keep].astype(int), sample_weight=w[keep])
        q_te = pl.predict_proba(_logit(p_te).reshape(-1, 1))[:, 1]
        rows.append({
            "t_cost": float(G[j_cost]), "t_f1": float(G[j_f1]), "t_plateau": t_plat,
            "test_cost": float(test_cost_at[j_cost]), "test_f1": float(test_cost_at[j_f1]),
            "test_plateau": float(row_cost(p_te >= t_plat, y_te, a_te, **costs).sum()),
            "test_elkan": float(row_cost(q_te >= t_star, y_te, a_te, **costs).sum()),
            "test_bayes_cal": float(row_cost(bayes_flag(q_te, a_te, **costs), y_te, a_te,
                                             **costs).sum()),
            "val_frauds": float((w * y_val).sum()),
        })
    return rows, float(G[int(np.argmin(test_cost_at))]), float(test_cost_at.min())


# --- operational capacity -------------------------------------------------------
def capacity_flags(p_test, q_test, a_test, k, rank, c_review=C.C_REVIEW,
                   c_friction=C.C_FRICTION, share=C.SHARE):
    """Top-k alerts in one test window by a ranking score (stable order)."""
    if rank == "probability":
        score = p_test
    elif rank == "expected_loss":
        score = q_test * share * a_test
    elif rank == "net_benefit":
        score = q_test * share * a_test - c_review - (1 - q_test) * c_friction
    else:
        raise ValueError(rank)
    order = np.argsort(-score, kind="stable")[:k]
    if rank == "net_benefit":
        order = order[score[order] > 0]                     # never work a loss-making alert
    flag = np.zeros(len(score), dtype=bool)
    flag[order] = True
    return flag


# --- robustness summary ---------------------------------------------------------
def robustness(table, policies=C.POLICIES):
    """table: DataFrame with columns scenario, policy, total. Returns per-policy
    robustness metrics over scenarios (regret vs cheapest of the evaluated policies)."""
    import pandas as pd
    piv = table.pivot(index="scenario", columns="policy", values="total")[list(policies)]
    best = piv.min(axis=1)
    saving = 100 * (1 - piv.div(piv["default"], axis=0))
    regret = piv.sub(best, axis=0)
    regret_pct = 100 * regret.div(best, axis=0)
    rows = []
    for p in policies:
        rows.append({"policy": p,
                     "beats_default_pct": 100 * float((piv[p] < piv["default"]).mean()),
                     "saving_median": float(saving[p].median()),
                     "saving_worst": float(saving[p].min()),
                     "saving_best": float(saving[p].max()),
                     "cheapest_pct": 100 * float((piv[p] == best).mean()),
                     "regret_mean_eur": float(regret[p].mean()),
                     "regret_max_eur": float(regret[p].max()),
                     "regret_mean_pct": float(regret_pct[p].mean()),
                     "regret_max_pct": float(regret_pct[p].max())})
    return pd.DataFrame(rows)


# --- amount-band disparities ----------------------------------------------------
def band_table(flag, y, amount, edges=None):
    edges = C.AMOUNT_BANDS if edges is None else edges
    y = np.asarray(y).astype(bool); flag = np.asarray(flag).astype(bool)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (amount >= lo) & (amount < hi)
        leg, fr = m & ~y, m & y
        rows.append({"band_low": lo, "band_high": hi,
                     "n_legit": int(leg.sum()), "false_alarms": int((flag & leg).sum()),
                     "fpr_pct": 100 * float((flag & leg).sum() / max(leg.sum(), 1)),
                     "n_fraud": int(fr.sum()), "frauds_caught": int((flag & fr).sum()),
                     "detection_pct": 100 * float((flag & fr).sum() / fr.sum()) if fr.sum() else np.nan,
                     "fraud_value": float(amount[fr].sum()),
                     "value_caught": float(amount[flag & fr].sum())})
    return rows


def break_even_friction(b_a, b_b):
    """Friction cost per false alarm at which fixed policy B (more alerts) stops being
    cheaper than fixed policy A: missed + review are friction-free, false alarms scale."""
    gain = (b_a["missed_eur"] - b_b["missed_eur"]) - (b_b["review_eur"] - b_a["review_eur"])
    extra_fp = b_b["fp"] - b_a["fp"]
    return gain / extra_fp if extra_fp > 0 else float("inf")


__all__ = ["grid_costs", "grid_f1", "plateau_threshold", "calibration_stats",
           "reliability_table", "ablation_flags", "stability", "capacity_flags",
           "robustness", "band_table", "break_even_friction", "breakdown"]
