from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=common.CACHE / "experts_oof.npy")
    args = ap.parse_args()
    d = common.load(); D, rows = d["data"], d["rows"]
    rk = np.load(common.CACHE / "knn_rich.npz")
    X = np.concatenate([D["base"], D["onehot"], D["probas"], rk["feats"]], 1).astype(np.float32)
    y, w, ridx = D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64), D["row_flat"]
    folds = D["folds"]
    sources = d["meta"]["sources"]
    groups = {"code": {"Apps", "BigCodeBench", "DS1000", "Mbpp"},
              "chat": {"ShareGPT"},
              "instruct": {"Alpaca", "DollyDataset"}}
    src_ix = {s: i for i, s in enumerate(sources)}
    group_ix = {g: np.array([src_ix[s] for s in srcs], dtype=np.int64) for g, srcs in groups.items()}
    group_prob = {g: D["probas"][:, ix].sum(1) for g, ix in group_ix.items()}
    truth = np.array([next(g for g, ix in group_ix.items() if true_s in ix) for true_s in D["true_s"]])
    oof = np.zeros((len(rows), 3), dtype=np.float64)
    t0 = time.time()
    for fold in range(5):
        te_rows = np.where(folds == fold)[0]
        pred = np.zeros((len(te_rows), 3))
        weight_sum = np.zeros(len(te_rows))
        for gi, (g, ix) in enumerate(group_ix.items()):
            tr_rows = np.where((folds != fold) & np.isin(D["true_s"], ix))[0]
            tr = np.where(np.isin(ridx, tr_rows))[0]
            dtrain = lgb.Dataset(X[ridx[tr]], label=y[tr], weight=w[tr], free_raw_data=False)
            tri = np.zeros((len(te_rows), 3))
            for a, alpha in enumerate((0.1, 0.5, 0.9)):
                booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": args.threads},
                                    dtrain, num_boost_round=args.rounds)
                tri[:, a] = booster.predict(X[te_rows])
            tri.sort(axis=1)
            wg = group_prob[g][te_rows]
            pred += wg[:, None] * tri
            weight_sum += wg
            print(f"fold {fold} {g} n={len(tr_rows)} ({time.time()-t0:.0f}s)", flush=True)
        pred /= np.maximum(weight_sum, 1e-9)[:, None]
        pred.sort(axis=1)
        oof[te_rows] = pred
        print(f"fold {fold} {common.score_triples(pred, [rows[i] for i in te_rows])}", flush=True)
    fm = common.score_triples(oof, rows)
    print("CV", json.dumps(fm), flush=True)
    np.save(args.out, oof)


if __name__ == "__main__":
    main()
