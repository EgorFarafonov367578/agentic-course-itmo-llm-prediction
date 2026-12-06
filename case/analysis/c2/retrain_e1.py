from __future__ import annotations
import json, sys, time
from pathlib import Path
import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

OUT = common.ROOT / "cases/ar09/ways/e1-richknn-lgb"
# Same hyper-parameters as the family-CV run that produced lgb_rich.npy.
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def main() -> None:
    d = common.load(); D = d["data"]
    rk = np.load(common.CACHE / "knn_rich.npz")
    names = (d["meta"]["base_names"] + [f"model_{m}" for m in d["meta"]["models"]]
             + [f"src_{s}" for s in d["meta"]["sources"]] + list(rk["names"]))
    X = np.concatenate([D["base"], D["onehot"], D["probas"], rk["feats"]], 1).astype(np.float32)
    y, w, ridx = D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64), D["row_flat"]
    dtrain = lgb.Dataset(X[ridx], label=y, weight=w, feature_name=names, free_raw_data=False)
    t0 = time.time()
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": 12},
                            dtrain, num_boost_round=350)
        booster.save_model(str(OUT / f"model_{['lo','pred','hi'][a]}.txt"))
        print("saved", a, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
