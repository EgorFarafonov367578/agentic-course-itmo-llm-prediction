"""Family-CV OOF for the length-normalised target: label = log1p(output) - log1p(input_tokens).

Same feature matrix as e9 (knn6, rich, lex, pca, svd), same quantile boosters and
folds; only the target changes. Predictions are shifted back by log1p(input_tokens)
before the campaign metric and affine calibration are applied.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common
import exp_feats

OUT = common.CACHE / "ratio_oof.npy"
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def main() -> None:
    class A:
        knn6 = rich = pca = svd = lex = True
        char_svd = 0
    X, names, d = exp_feats.build_matrix(A())
    D, rows = d["data"], d["rows"]
    off = np.log1p(np.array([float(r["input_tokens"]) for r in rows]))
    y = D["y_flat"].astype(np.float64) - off[D["row_flat"]]
    w, ridx = D["w_flat"].astype(np.float64), D["row_flat"]
    folds = D["folds"]
    oof = np.zeros((len(rows), 3))
    t0 = time.time()
    for fold in range(5):
        tr = np.where(folds[ridx] != fold)[0]
        te = np.where(folds == fold)[0]
        dtrain = lgb.Dataset(X[ridx[tr]], label=y[tr], weight=w[tr],
                             feature_name=names, free_raw_data=True)
        pred = np.zeros((len(te), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": 3}, dtrain,
                                num_boost_round=400)
            pred[:, a] = booster.predict(X[te]) + off[te]
            del booster
        del dtrain
        gc.collect()
        pred.sort(axis=1)
        oof[te] = pred
        print(f"fold {fold} {common.score_triples(pred, [rows[i] for i in te])} "
              f"({time.time()-t0:.0f}s)", flush=True)
    raw = common.score_triples(oof, rows)
    print("CV", json.dumps(raw), flush=True)
    for nb, mode in ((3, "aff"), (5, "aff")):
        cvar.run(oof, D, rows, nb=nb, mode=mode, label="ratio")
    np.save(OUT, oof)
    OUT.with_suffix(".json").write_text(json.dumps(
        {**raw, "feature_names": names, "target": "log1p(y)-log1p(input)",
         "rounds": 400}, default=str, indent=2))


if __name__ == "__main__":
    main()
