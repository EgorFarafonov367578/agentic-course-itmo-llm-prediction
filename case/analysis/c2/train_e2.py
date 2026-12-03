"""Build the e2-dense-text-lgb package: PCA(dense embeddings) + SVD(TF-IDF) + 6 kNN
features + quantile LightGBM + honest source x tercile lambda tables."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import lightgbm as lgb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, calibrate

OUT = common.ROOT / "cases/ar09/ways/e2-dense-text-lgb"
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3,
                         max_features=300000, lowercase=True, strip_accents="unicode")
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)
N_PCA, N_SVD, ROUNDS = 64, 100, 400


def main() -> None:
    d = common.load(); D, rows = d["data"], d["rows"]
    t0 = time.time()
    pca = TruncatedSVD(n_components=N_PCA, random_state=17).fit(D["emb"])
    z_emb = pca.transform(D["emb"]).astype(np.float32)
    np.save(OUT / "pca_components.npy", pca.components_.astype(np.float32))

    vec = TfidfVectorizer(**VECTORIZER_KWARGS)
    tf_all = vec.fit_transform([r["prompt"] for r in rows])
    vocab = {term: int(ix) for term, ix in vec.vocabulary_.items()}
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    np.save(OUT / "idf.npy", vec.idf_.astype(np.float64))
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(tf_all, [r["source"] for r in rows])
    assert list(clf.classes_) == d["meta"]["sources"]
    np.save(OUT / "coef.npy", clf.coef_.astype(np.float32))
    np.save(OUT / "intercept.npy", clf.intercept_.astype(np.float32))
    svd = TruncatedSVD(n_components=N_SVD, random_state=17).fit(tf_all)
    np.save(OUT / "svd_components.npy", svd.components_.astype(np.float32))
    z_svd = svd.transform(tf_all).astype(np.float32)
    print(f"pca/svd fitted ({time.time() - t0:.0f}s)", flush=True)

    names = (d["meta"]["base_names"] + [f"model_{m}" for m in d["meta"]["models"]]
             + [f"src_{s}" for s in d["meta"]["sources"]]
             + ["knn_lo", "knn_pred", "knn_hi", "knn_smax", "knn_dlog", "knn_w"]
             + [f"emb_{i}" for i in range(N_PCA)] + [f"svd_{i}" for i in range(N_SVD)])
    X = np.concatenate([D["base"], D["onehot"], D["probas"], D["knn_feats"], z_emb, z_svd],
                       1).astype(np.float32)
    y, w, ridx = D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64), D["row_flat"]
    dtrain = lgb.Dataset(X[ridx], label=y, weight=w, feature_name=names, free_raw_data=False)
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": 8},
                            dtrain, num_boost_round=ROUNDS)
        booster.save_model(str(OUT / f"model_{['lo','pred','hi'][a]}.txt"))
        print("saved", a, round(time.time() - t0, 1), flush=True)

    oof = np.load(common.CACHE / "lgb_emb64_svd100.npy")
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
    params.update({"candidate": "e2-dense-text-lgb", "feature_names": names,
                   "bucket_edges": edges.tolist(),
                   "lam_lo_table": tabs["lo"].tolist(), "lam_hi_table": tabs["hi"].tolist(),
                   "lgb_params": {**PARAMS, "rounds": ROUNDS},
                   "n_pca": N_PCA, "n_svd": N_SVD, "train_rows": len(rows),
                   "cv": {k: float(v) for k, v in cv.items()},
                   "raw_cv": {k: float(v) for k, v in raw.items()},
                   "calibration_folds": info["folds"]})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": cv, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
