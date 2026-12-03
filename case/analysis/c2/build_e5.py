"""Build e5-stack-affi: per-(source, tercile) learned weights over four branches
(e1 rich-kNN LGB, e2 dense-text LGB, e4 all-feature LGB, control kNN triple) plus
affine interval calibration, and retrain the e1 branch at the OOF round count."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import QuantileRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common

OUT = common.ROOT / "cases/ar09/ways/e5-stack-affi"
CACHE = common.CACHE
NB = 3
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def simplex(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / len(w))


def main() -> None:
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    branches = {
        "e1": np.load(CACHE / "lgb_rich.npy"),
        "e2": np.load(CACHE / "lgb_emb64_svd100.npy"),
        "e4": np.load(CACHE / "e4_oof.npy"),
        "knn": np.load(CACHE / "knn_triples.npy"),
    }
    names = list(branches)
    preds = np.stack([branches[b][:, 1] for b in names], 1)
    true_s = D["true_s"]
    n_src = len(meta["sources"])
    edges = np.quantile(preds.mean(1), np.linspace(1 / NB, 1 - 1 / NB, NB - 1))
    bucket = np.searchsorted(edges, preds.mean(1), side="right")
    W = np.full((n_src, NB, len(names)), 1.0 / len(names))
    y_row = np.asarray([np.mean(np.log1p(r["outputs"])) for r in rows])
    for s in range(n_src):
        for b in range(NB):
            g = np.where((true_s == s) & (bucket == b))[0]
            qr = QuantileRegressor(quantile=0.5, alpha=0.0, fit_intercept=False,
                                   solver="highs")
            qr.fit(preds[g], y_row[g])
            W[s, b] = simplex(qr.coef_)
    print("weights mean", W.mean((0, 1)).round(3), flush=True)

    stack = np.load(CACHE / "stack_oof.npy")
    raw = common.score_triples(stack, rows)
    aff = cvar.run(stack, D, rows, nb=NB, mode="aff", label="e5-deploy")
    sedges = np.quantile(stack[:, 1], np.linspace(1 / NB, 1 - 1 / NB, NB - 1))
    sbucket = np.searchsorted(sedges, stack[:, 1], side="right")
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, NB, 2), np.nan)
        for s in range(n_src):
            for b in range(NB):
                g = np.where((true_s == s) & (sbucket == b))[0]
                if len(g) >= cvar.MIN_CELL:
                    tab[s, b] = cvar._fit_cell(stack, g, side, D, "aff")
            ok = ~np.isnan(tab[s, :, 0])
            if ok.any() and not ok.all():
                tab[s][~ok] = np.nanmean(tab[s][ok], axis=0)
        na = np.isnan(tab[:, 0, 0])
        if na.any():
            tab[na] = np.nanmean(tab, axis=0)
        tabs[side] = tab

    rk = np.load(CACHE / "knn_rich.npz")
    e1_names = (meta["base_names"] + [f"model_{m}" for m in meta["models"]]
                + [f"src_{s}" for s in meta["sources"]] + list(rk["names"]))
    X1 = np.concatenate([D["base"], D["onehot"], D["probas"], rk["feats"]], 1).astype(np.float32)
    y, w, ridx = (D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64),
                  D["row_flat"])
    dtrain = lgb.Dataset(X1[ridx], label=y, weight=w, feature_name=e1_names,
                         free_raw_data=True)
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": 4}, dtrain,
                            num_boost_round=400)
        booster.save_model(str(OUT / f"model_e1_{['lo','pred','hi'][a]}.txt"))
        del booster
        gc.collect()
        print("e1 booster", a, flush=True)
    del dtrain
    gc.collect()

    e2p = json.loads((common.ROOT / "cases/ar09/ways/e2-dense-text-lgb/params.json").read_text())
    e4p = json.loads((OUT.parent / "e4-allfeat-lgb/params.json").read_text())
    base = json.loads((common.D5 / "params.json").read_text())
    params = {k: base[k] for k in ("models", "classes", "k", "kernel_tau", "tau_len",
                                   "src_exp", "emb_models", "emb_max_seq", "emb_prefixes",
                                   "global_quantiles_tokens")}
    params.update({
        "candidate": "e5-stack-affi",
        "branch_order": names,
        "branch_features": {"e1": e1_names, "e2": e2p["feature_names"],
                            "e4": e4p["feature_names"]},
        "weights": W.tolist(),
        "bucket_edges": sedges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "affine source x pred-tercile on the blended triple",
        "cv": {k: float(v) for k, v in aff.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()},
        "train_rows": len(rows)})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": aff, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
