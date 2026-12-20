"""Example-dependent cost model (Correa Bahnsen et al., 2013, plus a friction term)."""

from __future__ import annotations

import numpy as np

from . import config as C


def row_cost(flag, y, amount, c_review=C.C_REVIEW, c_friction=C.C_FRICTION, share=C.SHARE,
             effect=C.EFFECT):
    """Cost of each decision: every alert costs c_review, every false alarm adds
    c_friction, every missed fraud costs share * amount. A caught fraud still loses
    (1 - effect) * share * amount (effect = share of a flagged fraud's loss prevented)."""
    flag = np.asarray(flag).astype(bool)
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    return (flag * c_review
            + (flag & ~y) * c_friction
            + (~flag & y) * amount * share
            + (flag & y) * amount * share * (1 - effect))


def breakdown(flag, y, amount, c_review=C.C_REVIEW, c_friction=C.C_FRICTION, share=C.SHARE,
              effect=C.EFFECT):
    """Counts and EUR components of one set of decisions."""
    flag = np.asarray(flag).astype(bool)
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum())
    missed = float((amount * share)[~flag & y].sum()
                   + (amount * share * (1 - effect))[flag & y].sum())
    review = float(flag.sum() * c_review)
    friction = float(fp * c_friction)
    return {"tp": tp, "fp": fp, "fn": fn, "alerts": int(flag.sum()),
            "missed_eur": missed, "review_eur": review, "friction_eur": friction,
            "total_eur": missed + review + friction,
            "caught_value_eur": float(amount[flag & y].sum())}


def total_cost(flag, y, amount, **costs) -> float:
    return float(row_cost(flag, y, amount, **costs).sum())
