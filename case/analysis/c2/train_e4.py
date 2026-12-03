"""Build e4-allfeat-lgb: one LightGBM over PCA(emb) + SVD(TF-IDF) + 6 kNN + 26 rich,
with honest source x tercile affine interval calibration (lambda and offset)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate
import calib_variants as cvar
import common

OUT = common.ROOT / "cases/ar09/ways/e4-allfeat-lgb"
OOF = Path("/tmp/ar09-c2-analysis/e4_oof.npy")
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)
ROUNDS, NBUCKETS = 400, 3


def main() -> None:
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    pca = np.load(OUT / "pca_components.npy").astype(np.float32)
    svd = np.load(OUT / "svd_components.npy").astype(np.float32)
    z_emb = (D["emb"] @ pca.T).astype(np.float32)
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3,
                          max_features=300000, lowercase=True, strip_accents="unicode")
    tf = vec.fit_transform([r["prompt"] for r in rows])
    z_svd = np.asarray(tf @ svd.T, dtype=np.float32)
    rk = np.load(common.CACHE / "knn_rich.npz")
    rich = rk["feats"].astype(np.float32)
    knn6 = D["knn_feats"].astype(np.float32)
    names = (meta["base_names"] + [f"model_{m}" for m in meta["models"]]
             + [f"src_{s}" for s in meta["sources"]]
             + ["knn_lo", "knn_pred", "knn_hi", "knn_smax", "knn_dlog", "knn_w"]
             + list(rk["names"]) + [f"emb_{i}" for i in range(z_emb.shape[1])]
             + [f"svd_{i}" for i in range(z_svd.shape[1])])
    X = np.concatenate([D["base"], D["onehot"], D["probas"], knn6, rich, z_emb, z_svd],
                       1).astype(np.float32)
    assert X.shape[1] == len(names), (X.shape, len(names))
    y, w, ridx = (D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64),
                  D["row_flat"])
    dtrain = lgb.Dataset(X[ridx], label=y, weight=w, feature_name=names,
                         free_raw_data=True)
    t0 = time.time()
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": 4},
                            dtrain, num_boost_round=ROUNDS)
        booster.save_model(str(OUT / f"model_{['lo','pred','hi'][a]}.txt"))
        del booster
        gc.collect()
        print("saved", a, round(time.time() - t0, 1), flush=True)
    del dtrain
    gc.collect()

    (OUT / "feature_names.json").write_text(json.dumps(names, ensure_ascii=False))

    oof = np.load(OOF)
    raw = common.score_triples(oof, rows)
    cal, info = calibrate.honest(oof, D, rows, buckets=True, d_meta=meta)
    lam_cv = common.score_triples(cal, rows)
    aff_cv = cvar.run(oof, D, rows, nb=NBUCKETS, mode="aff", label="e4-deploy")
    edges = np.quantile(oof[:, 1], np.linspace(1 / NBUCKETS, 1 - 1 / NBUCKETS, NBUCKETS - 1))
    bucket = np.searchsorted(edges, oof[:, 1], side="right")
    n_src = len(meta["sources"])
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, NBUCKETS, 2), np.nan)
        for s in range(n_src):
            for b in range(NBUCKETS):
                g = np.where((D["true_s"] == s) & (bucket == b))[0]
                if len(g) >= cvar.MIN_CELL:
                    tab[s, b] = cvar._fit_cell(oof, g, side, D, "aff")
            ok = ~np.isnan(tab[s, :, 0])
            if ok.any() and not ok.all():
                tab[s][~ok] = np.nanmean(tab[s][ok], axis=0)
        na = np.isnan(tab[:, 0, 0])
        if na.any():
            tab[na] = np.nanmean(tab, axis=0)
        tabs[side] = tab
    base = json.loads((common.D5 / "params.json").read_text())
    params = {k: base[k] for k in ("models", "classes", "k", "kernel_tau", "tau_len",
                                   "src_exp", "emb_models", "emb_max_seq", "emb_prefixes",
                                   "global_quantiles_tokens")}
    params.update({
        "candidate": "e4-allfeat-lgb", "feature_names": names,
        "bucket_edges": edges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "affine source x pred-tercile (pinball grid)",
        "lgb_params": {**PARAMS, "rounds": ROUNDS},
        "n_pca": int(z_emb.shape[1]), "n_svd": int(z_svd.shape[1]),
        "train_rows": len(rows),
        "cv": {k: float(v) for k, v in aff_cv.items()},
        "cv_lambda_only": {k: float(v) for k, v in lam_cv.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()},
        "calibration_folds": info["folds"]})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"affine_cv": aff_cv, "lambda_cv": lam_cv, "raw": raw},
                     default=float), flush=True)


if __name__ == "__main__":
    main()
