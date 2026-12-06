"""Per-model expert medians: one LightGBM quantile(0.5) per served model id.

Ragged model behaviour (token-length priors, instruction style) may be lost in a
single one-hot booster. Each expert sees only its model's rows. Intervals are taken
from a global OOF triple and re-calibrated affinely around the expert median.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, required=True, help="global triple for lo/hi")
    ap.add_argument("--blocks", default="knn6,rich,pca,svd")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import exp_feats
    class A:
        knn6 = "knn6" in args.blocks
        rich = "rich" in args.blocks
        pca = "pca" in args.blocks
        svd = "svd" in args.blocks
        char_svd = 0
    X, names, d = exp_feats.build_matrix(A())
    D, rows, meta = d["data"], d["rows"], d["meta"]
    y, w, ridx = D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64), D["row_flat"]
    folds = D["folds"]
    models = meta["models"]
    model_ix = np.asarray([models.index(r["model"]) for r in rows])
    params = dict(objective="quantile", alpha=0.5, learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, verbose=-1, seed=17, num_threads=args.threads)
    pred = np.zeros(len(rows))
    t0 = time.time()
    for fold in range(5):
        te = np.where(folds == fold)[0]
        for m in range(len(models)):
            tr = np.where((folds != fold) & (model_ix == m))[0]
            te_m = te[model_ix[te] == m]
            if len(te_m) == 0 or len(tr) == 0:
                continue
            mask = np.zeros(len(ridx), dtype=bool)
            mask[np.isin(ridx, tr)] = True
            dtrain = lgb.Dataset(X[ridx[mask]], label=y[mask], weight=w[mask],
                                 feature_name=names, free_raw_data=True)
            booster = lgb.train(params, dtrain, num_boost_round=args.rounds)
            pred[te_m] = booster.predict(X[te_m])
            del booster, dtrain, mask
        gc.collect()
        print(f"fold {fold} ({time.time()-t0:.0f}s) mae="
              f"{np.mean([abs(np.mean(np.log1p(r['outputs'])) - pred[i]) for i, r in enumerate(rows) if folds[i]==fold]):.5f}",
              flush=True)
    tri = np.load(args.oof).copy()
    tri[:, 1] = pred
    tri[:, 0] = np.minimum(tri[:, 0], pred)
    tri[:, 2] = np.maximum(tri[:, 2], pred)
    print("raw", {k: round(float(v), 5) for k, v in common.score_triples(tri, rows).items()},
          flush=True)
    for nb, mode in ((3, "aff"),):
        cvar.run(tri, D, rows, nb=nb, mode=mode, label="permodel")
    np.save(args.out, tri)


if __name__ == "__main__":
    main()
