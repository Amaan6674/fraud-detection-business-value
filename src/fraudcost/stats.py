"""Stratified paired bootstrap of the cost difference between two policies."""

from __future__ import annotations

import numpy as np

from . import config as C


def paired_bootstrap(diff, window, reps=C.BOOT_REPS, seed=C.BOOT_SEED) -> dict:
    """Bootstrap the pooled sum of per-row cost differences A - B, resampling
    rows within each test window.

    Rows with zero difference add nothing to a resampled sum, so for each
    window only the number of non-zero rows drawn matters: it is binomial
    (n, n_nonzero/n), and those rows are drawn uniformly from the non-zero ones.
    This is equivalent to the full row bootstrap but much faster.
    A fresh generator default_rng(seed) is used for every call."""
    diff = np.asarray(diff, dtype=float)
    window = np.asarray(window)
    rng = np.random.default_rng(seed)
    sums = np.zeros(reps)
    for w in np.unique(window):
        seg = diff[window == w]
        n = len(seg)
        nz = np.flatnonzero(seg)
        hits = rng.binomial(n, len(nz) / n, size=reps)   # always drawn: keeps the RNG stream fixed
        if len(nz) == 0:
            continue
        for b in range(reps):
            sums[b] += seg[nz[rng.integers(0, len(nz), hits[b])]].sum()
    lo, med, hi = np.percentile(sums, [2.5, 50, 97.5])
    return {"observed": float(diff.sum()), "ci_low": float(lo), "median": float(med),
            "ci_high": float(hi)}


def sign_flip_test(diff, reps=None, seed=None) -> float:
    """Two-sided paired permutation (sign-flip) p-value for the pooled sum of per-row
    cost differences A - B. Under H0 the labels A/B of each row are exchangeable, so
    each difference keeps or flips its sign with probability 1/2, independently by row.
    p = (1 + #{|S*| >= |S|}) / (1 + reps)."""
    reps = C.PERM_REPS if reps is None else reps
    seed = C.PERM_SEED if seed is None else seed
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    obs = abs(d.sum())
    if len(d) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < reps:
        b = min(1000, reps - done)
        s = rng.integers(0, 2, size=(b, len(d)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(s @ d) >= obs - 1e-9).sum())
        done += b
    return (1 + hits) / (1 + reps)


def holm(pvals, alpha=None) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down adjustment. Returns adjusted p-values and rejection flags."""
    alpha = C.HOLM_ALPHA if alpha is None else alpha
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj, adj <= alpha


def block_bootstrap(diff, window, time_s, minutes, reps=C.BOOT_REPS, seed=None) -> dict:
    """Circular moving-block bootstrap of the pooled sum of per-row differences.
    Within each test window, rows (in time order) are resampled in blocks of
    consecutive rows; the block length in rows corresponds to `minutes` of the
    window's average transaction rate."""
    seed = C.BLOCK_SEED if seed is None else seed
    diff = np.asarray(diff, dtype=float)
    window = np.asarray(window)
    rng = np.random.default_rng(seed)
    sums = np.zeros(reps)
    n_blocks = {}
    for w in np.unique(window):
        idx = window == w
        seg, t = diff[idx], np.asarray(time_s, dtype=float)[idx]
        n = len(seg)
        span = t.max() - t.min()
        L = max(1, int(round(n * minutes * 60 / span)))
        k = int(np.ceil(n / L))
        n_blocks[int(w)] = k
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([seg, seg]))])
        starts = rng.integers(0, n, size=(reps, k))
        full = cs[starts + L] - cs[starts]
        last = n - (k - 1) * L                                  # the last block is truncated
        full[:, -1] = cs[starts[:, -1] + last] - cs[starts[:, -1]]
        sums += full.sum(axis=1)
    lo, hi = np.percentile(sums, [2.5, 97.5])
    return {"observed": float(diff.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "blocks_per_window": ";".join(str(n_blocks[w]) for w in sorted(n_blocks))}
