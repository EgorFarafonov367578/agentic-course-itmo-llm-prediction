"""Two-stage interval model: median model + LightGBM spread model.

The median triple comes from a stored OOF file. A second LightGBM (L2) is
trained per family fold on |y - pred| with the same feature blocks; intervals
are pred -/+ scale * spread with scales fitted per source x tercile by pinball.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import calib_variants as cvar

SCALE = np.round(np.arange(0.5, 3.001, 0.05), 3)
MIN_CELL = 300


def fit_scale(spread, pred, g, side, data):
    q, q2 = (0.1, 0.9) if side == "lo" else (0.9, 0.1)
    row_flat, y_flat, w_flat = data["row_flat"], data["y_flat"], data["w_flat"]
    mask = np.isin(row_flat, g)
    local = np.searchsorted(g, row_flat[mask])
    y, w = y_flat[mask], w_flat[mask]
    best, best_val = 1.0, None
    for a in SCALE:
        v = (pred[g] - a * spread[g]) if side == "lo" else (pred[g] + a * spread[g])
        u = y - v[local]
        val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
        if best_val is None or val < best_val:
            best, best_val = float(a), val
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--blocks", default="knn6,rich,pca,svd")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exp_feats
    class A:
        knn6 = "knn6" in args.blocks
        rich = "rich" in args.blocks
        pca = "pca" in args.blocks
        svd = "svd" in args.blocks
        char_svd = 0
    X, names, d = exp_feats.build_matrix(A())
    D, rows = d["data"], d["rows"]
    oof = np.load(args.oof)
    y, w, ridx = D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64), D["row_flat"]
    folds = D["folds"]
    resid = np.abs(y - oof[ridx, 1])
    params = dict(objective="regression", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, verbose=-1, seed=17, num_threads=args.threads)
    spread = np.zeros(len(rows))
    t0 = time.time()
    for fold in range(5):
        tr = np.where(folds[ridx] != fold)[0]
        te = np.where(folds == fold)[0]
        dtrain = lgb.Dataset(X[ridx[tr]], label=resid[tr], weight=w[tr],
                             feature_name=names, free_raw_data=True)
        booster = lgb.train(params, dtrain, num_boost_round=args.rounds)
        spread[te] = booster.predict(X[te])
        del booster, dtrain
        gc.collect()
        print(f"fold {fold} mean_spread={spread[te].mean():.4f} ({time.time()-t0:.0f}s)",
              flush=True)
    np.save(args.out.with_suffix(".spread.npy"), spread)
    pred = oof[:, 1]
    true_s = D["true_s"]
    n_src = int(true_s.max()) + 1
    nb = 3
    tri = np.zeros((len(rows), 3))
    for fold in range(5):
        tr = folds != fold
        te = np.where(folds == fold)[0]
        edges = np.quantile(pred[tr], np.linspace(1 / nb, 1 - 1 / nb, nb - 1))
        bucket = np.searchsorted(edges, pred, side="right")
        tab = {s: np.ones((n_src, nb)) for s in ("lo", "hi")}
        for side in ("lo", "hi"):
            for s in range(n_src):
                for b in range(nb):
                    g = np.where(tr & (true_s == s) & (bucket == b))[0]
                    if len(g) >= MIN_CELL:
                        tab[side][s, b] = fit_scale(spread, pred, g, side, D)
                ok = tab[side][s] > 0
                if ok.any() and not ok.all():
                    tab[side][s] = np.where(ok, tab[side][s], np.mean(tab[side][s][ok]))
        tri[te, 1] = pred[te]
        tri[te, 0] = pred[te] - tab["lo"][true_s[te], bucket[te]] * spread[te]
        tri[te, 2] = pred[te] + tab["hi"][true_s[te], bucket[te]] * spread[te]
    res = common.score_triples(tri, rows)
    print("sigma CV", json.dumps({k: round(float(v), 6) for k, v in res.items()}), flush=True)
    np.save(args.out, tri)
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
