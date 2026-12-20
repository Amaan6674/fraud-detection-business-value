"""Loading, feature construction and rolling out-of-time folds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def load_sorted(path=C.DATA_CSV) -> pd.DataFrame:
    """Read the ULB dataset, check its shape and sort it by Time (stable)."""
    df = pd.read_csv(path)
    if list(df.columns) != C.RAW_COLUMNS:
        raise ValueError(f"unexpected columns: {list(df.columns)}")
    if len(df) != C.EXPECTED_ROWS or int(df["Class"].sum()) != C.EXPECTED_FRAUDS:
        raise ValueError(f"expected {C.EXPECTED_ROWS} rows / {C.EXPECTED_FRAUDS} frauds, "
                         f"got {len(df)} / {int(df['Class'].sum())}")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def make_features(df: pd.DataFrame) -> np.ndarray:
    """V1..V28, log1p(Amount), hour since the first transaction modulo 24; in this order."""
    X = df[C.PCA_COLS].to_numpy(dtype=float)
    log_amount = np.log1p(df["Amount"].to_numpy(dtype=float))
    hour = (df["Time"].to_numpy(dtype=float) // 3600) % 24
    return np.column_stack([X, log_amount, hour])


def make_folds(n: int) -> list[dict]:
    """Rolling-origin folds with the exact integer arithmetic of the study."""
    folds = []
    for start, end in C.FOLDS:
        test = np.arange(int(n * start), int(n * end))
        val = np.arange(int(n * (start - C.VAL_FRACTION)), int(n * start))
        train = np.arange(0, int(n * (start - C.VAL_FRACTION)))
        folds.append({"train": train, "val": val, "test": test})
    return folds


def fold_line(i: int, f: dict, y: np.ndarray) -> str:
    t, v, s = f["train"], f["val"], f["test"]
    return (f"fold {i + 1}: train {len(t):,} ({int(y[t].sum())} fraud) | "
            f"val {len(v):,} ({int(y[v].sum())}) | test {len(s):,} ({int(y[s].sum())})")


def check_folds(folds: list[dict], y: np.ndarray) -> None:
    """Abort if any fold differs from the expected design."""
    for i, (f, exp) in enumerate(zip(folds, C.EXPECTED_FOLDS)):
        got = (len(f["train"]), int(y[f["train"]].sum()), len(f["val"]), int(y[f["val"]].sum()),
               len(f["test"]), int(y[f["test"]].sum()))
        if got != exp:
            raise AssertionError(f"fold {i + 1}: got {got}, expected {exp}")
