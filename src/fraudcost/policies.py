"""Calibration and the six decision policies. Every parameter is set on the
validation window (or, for Elkan's t*, on the training data) of its fold."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config as C
from .costs import row_cost


# --- calibration -------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), C.PLATT_CLIP, 1 - C.PLATT_CLIP)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Platt:
    """Platt scaling: logistic regression on the logit of the raw score."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression(**C.PLATT_PARAMS).fit(_logit(p), np.asarray(y).astype(int))
        return self

    def transform(self, p):
        return self.lr_.predict_proba(_logit(p))[:, 1]


# --- threshold search --------------------------------------------------------
def f1_at(p, y, t) -> float:
    flag = p >= t
    y = y.astype(bool)
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def best_f1_threshold(p, y, grid=C.THRESHOLD_GRID) -> float:
    scores = [f1_at(p, y, t) for t in grid]
    return float(grid[int(np.argmax(scores))])          # first maximum


def best_cost_threshold(p, y, amount, grid=C.THRESHOLD_GRID, **costs) -> float:
    totals = [row_cost(p >= t, y, amount, **costs).sum() for t in grid]
    return float(grid[int(np.argmin(totals))])           # first minimum


# --- decision rules ----------------------------------------------------------
def bayes_flag(p, amount, c_review=C.C_REVIEW, c_friction=C.C_FRICTION, share=C.SHARE,
               effect=C.EFFECT):
    """Amount-dependent rule: flag if the loss that flagging prevents exceeds the
    expected cost of flagging: p*effect*share*amount > c_review + (1-p)*c_friction."""
    p = np.asarray(p, dtype=float)
    return p * effect * share * np.asarray(amount, dtype=float) > c_review + (1 - p) * c_friction


def elkan_threshold(mean_fraud_amount, c_review=C.C_REVIEW, c_friction=C.C_FRICTION,
                    share=C.SHARE, effect=C.EFFECT) -> float:
    """Global break-even probability: the p at which flagging and passing a
    transaction of the mean fraud amount cost the same,
    p*effect*share*A = c_review + (1-p)*c_friction
    =>  t* = (c_review + c_friction) / (effect*share*A + c_friction)."""
    return (c_review + c_friction) / (effect * share * mean_fraud_amount + c_friction)


def decide_fold(p_val, y_val, amt_val, p_test, amt_test, mean_train_fraud_amount,
                c_review=C.C_REVIEW, c_friction=C.C_FRICTION, share=C.SHARE,
                effect=C.EFFECT, platt: Platt | None = None):
    """Flags on the test window for every policy, plus the thresholds used."""
    costs = dict(c_review=c_review, c_friction=c_friction, share=share, effect=effect)
    if platt is None:
        platt = Platt().fit(p_val, y_val)
    q_test = platt.transform(p_test)
    t_f1 = best_f1_threshold(p_val, y_val)  # cost-free: unchanged by any cost parameter
    t_cost = best_cost_threshold(p_val, y_val, amt_val, **costs)
    t_star = elkan_threshold(mean_train_fraud_amount, **costs)
    flags = {
        "default": p_test >= C.DEFAULT_THRESHOLD,
        "f1": p_test >= t_f1,
        "cost": p_test >= t_cost,
        "bayes_raw": bayes_flag(p_test, amt_test, **costs),
        "bayes_cal": bayes_flag(q_test, amt_test, **costs),
        "theory_cal": q_test >= t_star,
    }
    thresholds = {"default": C.DEFAULT_THRESHOLD, "f1": t_f1, "cost": t_cost, "theory_cal": t_star}
    return flags, thresholds, q_test
