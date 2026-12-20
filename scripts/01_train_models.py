"""Step 1: train the three models on every rolling fold and save their scores.

Output: results/predictions.npz with y, amount (time-sorted), per-fold
train_end / val / test indices, and validation and test scores of every model.
All later steps work from this file only and never retrain.
"""

import time

import numpy as np

from fraudcost import config as C
from fraudcost.data import check_folds, fold_line, load_sorted, make_features, make_folds
from fraudcost.models import fit_predict


def main():
    t0 = time.time()
    df = load_sorted()
    X = make_features(df)
    y = df["Class"].to_numpy(dtype=int)
    amount = df["Amount"].to_numpy(dtype=float)
    print(f"data: {len(df):,} rows, {y.sum()} frauds, {X.shape[1]} features")

    folds = make_folds(len(df))
    for i, f in enumerate(folds):
        print(fold_line(i, f, y))
    check_folds(folds, y)
    print("folds match the expected design")

    out = {"y": y, "amount": amount}
    for i, f in enumerate(folds):
        out[f"train_end_{i}"] = np.array(len(f["train"]))
        out[f"val_idx_{i}"] = f["val"]
        out[f"test_idx_{i}"] = f["test"]
        for m in C.MODELS:
            t1 = time.time()
            p_val, p_test = fit_predict(m, X[f["train"]], y[f["train"]], X[f["val"]], X[f["test"]])
            out[f"{m}_val_{i}"] = p_val
            out[f"{m}_test_{i}"] = p_test
            print(f"  fold {i + 1} {m}: {time.time() - t1:.0f}s", flush=True)

    C.RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(C.PREDICTIONS, **out)
    print(f"saved {C.PREDICTIONS.relative_to(C.ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
