from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-pca", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-knn", action="store_true")
    ap.add_argument("--tfidf-svd", type=int, default=0)
    ap.add_argument("--rich-knn", action="store_true")
    ap.add_argument("--out", type=Path, default=common.CACHE / "lgb_oof.npy")
    args = ap.parse_args()
    d = common.load(); D, rows = d["data"], d["rows"]
    parts = [D["base"], D["onehot"], D["probas"]]
    knn_names = []
    if not args.no_knn:
        if args.rich_knn:
            rk = np.load(common.CACHE / "knn_rich.npz")
            parts.append(rk["feats"]); knn_names = list(rk["names"])
        else:
            parts.append(D["knn_feats"]); knn_names = ["knn_lo", "knn_pred", "knn_hi", "knn_smax", "knn_dlog", "knn_w"]
    emb = None
    if args.emb_pca > 0:
        from sklearn.decomposition import TruncatedSVD
        emb = TruncatedSVD(n_components=args.emb_pca, random_state=17).fit_transform(D["emb"]).astype(np.float32)
        parts.append(emb)
    svd_feats = None
    if args.tfidf_svd > 0:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000, lowercase=True, strip_accents="unicode")
        tf = vec.fit_transform([r["prompt"] for r in rows])
        svd_feats = TruncatedSVD(n_components=args.tfidf_svd, random_state=17).fit_transform(tf).astype(np.float32)
        parts.append(svd_feats)
    names = (d["meta"]["base_names"] + [f"model_{m}" for m in d["meta"]["models"]]
             + [f"src_{s}" for s in d["meta"]["sources"]]
             + knn_names
             + ([] if emb is None else [f"emb_{i}" for i in range(emb.shape[1])])
             + ([] if svd_feats is None else [f"svd_{i}" for i in range(svd_feats.shape[1])]))
    X = np.concatenate(parts, axis=1).astype(np.float32)
    y, w, ridx = D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64), D["row_flat"]
    folds = D["folds"]
    oof = np.zeros((len(rows), 3), dtype=np.float64)
    t0 = time.time()
    for fold in range(5):
        tr = np.where(folds[ridx] != fold)[0]
        te_rows = np.where(folds == fold)[0]
        dtrain = lgb.Dataset(X[ridx[tr]], label=y[tr], weight=w[tr], feature_name=names, free_raw_data=False)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": args.threads},
                                dtrain, num_boost_round=args.rounds)
            pred[:, a] = booster.predict(X[te_rows])
        pred.sort(axis=1)
        oof[te_rows] = pred
        print(f"fold {fold} {common.score_triples(pred, [rows[i] for i in te_rows])} ({time.time()-t0:.0f}s)", flush=True)
    fm = common.score_triples(oof, rows)
    print("CV", json.dumps(fm), flush=True)
    np.save(args.out, oof)
    (args.out.with_suffix(".json")).write_text(json.dumps({**fm, "args": vars(args)}, default=str, indent=2))


if __name__ == "__main__":
    main()
