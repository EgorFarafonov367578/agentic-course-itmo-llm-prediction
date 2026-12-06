from __future__ import annotations
import json, sys, time
from pathlib import Path
import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, calibrate

OUT = common.ROOT / "cases/ar09/ways/e1-richknn-lgb"
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def main() -> None:
    d = common.load(); D, rows = d["data"], d["rows"]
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
        print("saved", a, time.time() - t0, flush=True)
    oof = np.load("/tmp/ar09-c2-analysis/lgb_rich.npy")
    cal, info = calibrate.honest(oof, D, rows, buckets=True, d_meta=d["meta"])
    cv = common.score_triples(cal, rows); raw = common.score_triples(oof, rows)
    edges = np.quantile(oof[:, 1], [1/3, 2/3])
    bucket = np.searchsorted(edges, oof[:, 1], side="right")
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((len(d["meta"]["sources"]), 3), np.nan)
        for s in range(len(d["meta"]["sources"])):
            for b in range(3):
                g = np.where((D["true_s"] == s) & (bucket == b))[0]
                if len(g) >= calibrate.MIN_CELL:
                    tab[s, b] = calibrate._fit_side(oof, g, side, D)
            ok = ~np.isnan(tab[s])
            if ok.any() and not ok.all():
                tab[s] = np.where(ok, tab[s], np.mean(tab[s][ok]))
        nans = np.isnan(tab[:, 0])
        if nans.any():
            tab[nans] = np.nanmean(tab, axis=0)
        tabs[side] = tab
    base = json.loads((common.D5 / "params.json").read_text())
    params = {k: base[k] for k in ("models", "classes", "k", "kernel_tau", "tau_len",
                                   "src_exp", "emb_models", "emb_max_seq", "emb_prefixes",
                                   "global_quantiles_tokens")}
    params.update({"candidate": "e1-richknn-lgb", "feature_names": names,
                   "bucket_edges": edges.tolist(),
                   "lam_lo_table": tabs["lo"].tolist(), "lam_hi_table": tabs["hi"].tolist(),
                   "cv": {k: float(v) for k, v in cv.items()},
                   "raw_cv": {k: float(v) for k, v in raw.items()},
                   "calibration_folds": info["folds"]})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    (common.CACHE / "e1_cv.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": cv, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
