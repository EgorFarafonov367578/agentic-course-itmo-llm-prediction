"""Honest per-cell stacking of branch OOF triples.

For every family-CV fold, blend weights are fitted on the training folds only
(one non-negative simplex vector per source x predicted-tercile cell) by 0.5
quantile regression on row-level preds, then applied to the held-out fold.
Intervals inherit the same weights and are corrected by the affine per-cell
tables used in calib_variants.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import calib_variants as cv


def simplex(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / len(w))


def fit_weights(preds: np.ndarray, g: np.ndarray, rows: list[dict], data: dict) -> np.ndarray:
    from sklearn.linear_model import QuantileRegressor
    X = preds[g]
    y = np.asarray([np.mean(np.log1p(r["outputs"])) for r in rows], dtype=np.float64)[g]
    qr = QuantileRegressor(quantile=0.5, alpha=0.0, fit_intercept=False, solver="highs")
    qr.fit(X, y)
    return simplex(qr.coef_)


def main() -> None:
    paths = sys.argv[1:]
    d = common.load()
    data, rows = d["data"], d["rows"]
    branches = []
    for p in paths:
        name, path = p.split("=", 1)
        branches.append((name, np.load(path)))
    n_b = len(branches)
    preds = np.stack([b[1][:, 1] for b in branches], axis=1)
    los = np.stack([b[1][:, 0] for b in branches], axis=1)
    his = np.stack([b[1][:, 2] for b in branches], axis=1)
    folds = data["folds"]
    true_s = data["true_s"]
    n_src = int(true_s.max()) + 1
    nb = 3
    blend = np.zeros((len(rows), 3))
    for fold in range(5):
        tr = folds != fold
        te = np.where(folds == fold)[0]
        edges = np.quantile(preds[tr, :].mean(1), np.linspace(1 / nb, 1 - 1 / nb, nb - 1))
        bucket = np.searchsorted(edges, preds[:, :].mean(1), side="right")
        W = np.full((n_src, nb, n_b), 1.0 / n_b)
        for s in range(n_src):
            for b in range(nb):
                g = np.where(tr & (true_s == s) & (bucket == b))[0]
                if len(g) >= 200:
                    W[s, b] = fit_weights(preds, g, rows, data)
        w_row = W[true_s[te], bucket[te]]
        blend[te, 1] = np.sum(w_row * preds[te], axis=1)
        blend[te, 0] = np.sum(w_row * los[te], axis=1)
        blend[te, 2] = np.sum(w_row * his[te], axis=1)
        print(f"fold {fold} weights mean={W.mean((0, 1)).round(3)} "
              f"score={common.score_triples(blend[te], [rows[i] for i in te])['score']:.5f}",
              flush=True)
    raw = common.score_triples(blend, rows)
    print("stack raw", {k: round(float(v), 5) for k, v in raw.items()}, flush=True)
    for bnb, mode in ((3, "aff"), (3, "add"), (5, "aff")):
        cv.run(blend, data, rows, nb=bnb, mode=mode, label="stack")
    np.save("/tmp/ar09-c2-analysis/stack_oof.npy", blend)


if __name__ == "__main__":
    main()
