"""Family-CV OOF for a configurable feature set (shared by c2 candidates).

Feature blocks are appended in this fixed order:
base, onehot, source probas, knn6, rich, pca, svd, char_svd.
The deployed model trains on all train rows; this script only produces the
honest out-of-fold triples used for calibration tables and CV.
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

PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)


def char_matrix(rows: list[dict], n_char: int) -> np.ndarray:
    path = common.CACHE / f"char_svd_{n_char}.npy"
    if path.exists():
        return np.load(path)
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                          max_features=200000, sublinear_tf=True, lowercase=True)
    tf = vec.fit_transform([r["prompt"] for r in rows])
    z = TruncatedSVD(n_components=n_char, random_state=17).fit_transform(tf).astype(np.float32)
    np.save(path, z)
    return z


def build_matrix(args) -> tuple[np.ndarray, list[str], dict]:
    d = common.load()
    D, meta = d["data"], d["meta"]
    parts = [D["base"], D["onehot"], D["probas"]]
    names = (meta["base_names"] + [f"model_{m}" for m in meta["models"]]
             + [f"src_{s}" for s in meta["sources"]])
    knn_names = ["knn_lo", "knn_pred", "knn_hi", "knn_smax", "knn_dlog", "knn_w"]
    if args.knn6:
        parts.append(D["knn_feats"])
        names += knn_names
    if args.rich:
        rk = np.load(common.CACHE / "knn_rich.npz")
        parts.append(rk["feats"].astype(np.float32))
        names += list(rk["names"])
    if args.pca:
        comp = np.load(common.ROOT / "cases/ar09/ways/e4-allfeat-lgb/pca_components.npy").astype(np.float32)
        z = (D["emb"] @ comp.T).astype(np.float32)
        parts.append(z)
        names += [f"emb_{i}" for i in range(z.shape[1])]
    if args.svd:
        comp = np.load(common.ROOT / "cases/ar09/ways/e4-allfeat-lgb/svd_components.npy").astype(np.float32)
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3,
                              max_features=300000, lowercase=True, strip_accents="unicode")
        tf = vec.fit_transform([r["prompt"] for r in d["rows"]])
        z = tf @ comp.T
        if hasattr(z, "toarray"):
            z = z.toarray()
        z = np.asarray(z, dtype=np.float32)
        parts.append(z)
        names += [f"svd_{i}" for i in range(z.shape[1])]
    if getattr(args, "lex", False):
        lx = np.load(common.CACHE / "knn_rich_svd.npz")
        parts.append(lx["feats"].astype(np.float32))
        names += ["lex_" + n for n in lx["names"]]
    if args.char_svd:
        z = char_matrix(d["rows"], args.char_svd)
        parts.append(z)
        names += [f"csvd_{i}" for i in range(z.shape[1])]
    return np.concatenate(parts, axis=1).astype(np.float32), names, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knn6", action="store_true")
    ap.add_argument("--rich", action="store_true")
    ap.add_argument("--pca", action="store_true")
    ap.add_argument("--svd", action="store_true")
    ap.add_argument("--char-svd", type=int, default=0)
    ap.add_argument("--lex", action="store_true")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=300)
    ap.add_argument("--feature-fraction", type=float, default=0.8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    X, names, d = build_matrix(args)
    D, rows = d["data"], d["rows"]
    print(f"X={X.shape} blocks={len(names)}", flush=True)
    y, w, ridx = (D["y_flat"].astype(np.float64), D["w_flat"].astype(np.float64),
                  D["row_flat"])
    folds = D["folds"]
    params = {**PARAMS, "learning_rate": args.lr, "num_leaves": args.leaves,
              "min_data_in_leaf": args.min_leaf,
              "feature_fraction": args.feature_fraction, "seed": args.seed,
              "num_threads": args.threads}
    oof = np.zeros((len(rows), 3), dtype=np.float64)
    t0 = time.time()
    for fold in range(5):
        tr = np.where(folds[ridx] != fold)[0]
        te_rows = np.where(folds == fold)[0]
        dtrain = lgb.Dataset(X[ridx[tr]], label=y[tr], weight=w[tr],
                             feature_name=names, free_raw_data=True)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**params, "alpha": alpha}, dtrain,
                                num_boost_round=args.rounds)
            pred[:, a] = booster.predict(X[te_rows])
            del booster
        del dtrain
        gc.collect()
        pred.sort(axis=1)
        oof[te_rows] = pred
        print(f"fold {fold} {common.score_triples(pred, [rows[i] for i in te_rows])} "
              f"({time.time()-t0:.0f}s)", flush=True)
    fm = common.score_triples(oof, rows)
    print("CV", json.dumps(fm), flush=True)
    np.save(args.out, oof)
    args.out.with_suffix(".json").write_text(json.dumps(
        {**fm, "feature_names": names, "args": vars(args)}, default=str, indent=2))


if __name__ == "__main__":
    main()
