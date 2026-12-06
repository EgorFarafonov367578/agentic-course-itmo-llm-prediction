"""Разведка D (idea-2, вариант для кандидата): kNN-признаки в LGB на 2-way эмбеддингах.

Отличия от recon_knnfeat.py: --emb (по умолчанию 2-way bge+e5 @256 — тайминг-класс
финалиста), сохранение LGB-OOF и признаков на диск, сетка веса смеси w (не фикс 0.6),
λ-машина честная покфолдная. kNN-признаки: lo/pred/hi соседей, s_max, mean|Δlog1p tok|,
mean weight — из чужих фолдов; TF-IDF+SVD и бустеры в фолде — на 4 фолдах.

Запуск (harness-venv, 4 потока, один тяжёлый процесс):
  .../.venv/bin/python cases/ar09/analysis/d/recon_knnfeat2.py [--emb NAME.npy] [--tag TAG]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/egor/study/agents/project/arena-main-wt-b/cases/ar09/analysis/b")
from common_d import B_AN, HERE, load_cache, score_triples  # noqa: E402
from features import row_features  # noqa: E402
from recon_knnfeat import LGB_PARAMS, N_SVD, ROUNDS, VECTORIZER_KWARGS, build_oof_feats  # noqa: E402
from recon_lambda import MIN_CELL, N_BUCKETS, fit_side, make_flat  # noqa: E402

W_GRID = np.round(np.arange(0.30, 0.76, 0.05), 3)


def src_bucket_lambda(oof: np.ndarray, folds: np.ndarray, probas: np.ndarray,
                      true_s: np.ndarray, sources: list[str], flat: dict) -> np.ndarray:
    cal = oof.copy()
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1 / N_BUCKETS, 1 - 1 / N_BUCKETS,
                                                    N_BUCKETS - 1))
        bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), N_BUCKETS), np.nan)
            for s in range(len(sources)):
                for b in range(N_BUCKETS):
                    g = tr[(true_s[tr] == s) & (bucket_of[tr] == b)]
                    if len(g) >= MIN_CELL:
                        tab[s, b] = fit_side(oof, flat, g, side)
            for s in range(len(sources)):
                ok = ~np.isnan(tab[s])
                if ok.any() and not ok.all():
                    tab[s] = np.where(ok, tab[s], float(np.mean(tab[s][ok])))
            nans = np.isnan(tab[:, 0])
            if nans.any():
                tab[nans] = np.nanmean(tab, axis=0)
            tabs[side] = tab
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket_of[te]]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket_of[te]]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
    return cal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", default="emb_ens-bge-e5-ms256.npy")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    tag = args.tag or ("2way" if "bge-e5" in args.emb
                       else args.emb.replace("emb_", "").replace(".npy", ""))

    t0 = time.time()
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)

    feats = build_oof_feats(emb_name=args.emb)
    np.save(HERE / f"oof_knn_feats_{tag}.npy", feats)
    knn_oof = feats[:, :3].copy()
    knn_raw = score_triples(knn_oof, rows)
    print(f"[{tag}] kNN raw CV={knn_raw['score']:.5f} mae={knn_raw['mae']:.5f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    models_list = cache["models"]
    model_code = {m: i for i, m in enumerate(models_list)}
    train_path = Path("/home/egor/study/agents/project/arena-main/cases/ar09/dataset"
                      "/data/castillo.train.jsonl")
    texts_by_pid = {}
    with train_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            texts_by_pid.setdefault(rec["meta"]["prompt_id"], rec["input"]["prompt"])
    texts_rows = [texts_by_pid[r["prompt_id"]] for r in rows]

    feature_rows = []
    for i, r in enumerate(rows):
        f = row_features(texts_rows[i], r["model"], r["input_tokens"])
        f.pop("model")
        f.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(sources)})
        f.update({"knn_lo": float(feats[i, 0]), "knn_pred": float(feats[i, 1]),
                  "knn_hi": float(feats[i, 2]), "knn_smax": float(feats[i, 3]),
                  "knn_dlog": float(feats[i, 4]), "knn_wmean": float(feats[i, 5])})
        feature_rows.append(f)
    base_names = sorted(feature_rows[0])
    x_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                       for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32)
    names = base_names + ["model_code"]
    row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                              for i, r in enumerate(rows)])
    y_all = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in rows])
    print(f"[{tag}] base features: {x_base.shape[1]} ({time.time() - t0:.0f}s)", flush=True)

    oof = np.zeros((len(rows), 3), dtype=np.float64)
    for fold in range(5):
        tr_rows = np.where(folds != fold)[0]
        te_rows = np.where(folds == fold)[0]
        vec_f = TfidfVectorizer(**VECTORIZER_KWARGS)
        x_tr_text = vec_f.fit_transform([texts_rows[i] for i in tr_rows])
        svd_f = TruncatedSVD(n_components=N_SVD, random_state=17)
        z_tr = svd_f.fit_transform(x_tr_text)
        z_te = svd_f.transform(vec_f.transform([texts_rows[i] for i in te_rows]))
        z = np.zeros((len(rows), N_SVD), dtype=np.float32)
        z[tr_rows] = z_tr.astype(np.float32)
        z[te_rows] = z_te.astype(np.float32)
        x = np.concatenate([x_base, z], axis=1)
        fold_names = names + [f"svd{i}" for i in range(N_SVD)]
        tr_exp = folds[row_idx] != fold
        dtrain = lgb.Dataset(x[row_idx][tr_exp], label=y_all[tr_exp], weight=w_all[tr_exp],
                             feature_name=fold_names, categorical_feature=["model_code"],
                             free_raw_data=False)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**LGB_PARAMS, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
            pred[:, a] = booster.predict(x[te_rows])
        pred.sort(axis=1)
        oof[te_rows] = pred
        fm = score_triples(pred, [rows[i] for i in te_rows])
        print(f"[{tag}] fold {fold}: raw={fm['score']:.4f} mae={fm['mae']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    np.save(HERE / f"oof_lgb_knnfeat_{tag}.npy", oof)
    lgb_raw = score_triples(oof, rows)
    print(f"[{tag}] LGB+kNNfeats raw CV={lgb_raw['score']:.5f} mae={lgb_raw['mae']:.5f} "
          f"cov={lgb_raw['coverage']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    # λ только на LGB (без бленда) — вариант d4 «одиночная модель».
    cal_single = src_bucket_lambda(oof, folds, probas, true_s, sources, flat)
    single = score_triples(cal_single, rows)
    print(f"[{tag}] LGB+kNNfeats + λ CV={single['score']:.5f} mae={single['mae']:.5f} "
          f"cov={single['coverage']:.3f} width={single['width']:.3f}", flush=True)

    # Смесь с kNN-тройками + λ: сетка w.
    grid = []
    best = None
    for w in W_GRID:
        tri = w * knn_oof + (1.0 - w) * oof
        tri.sort(axis=1)
        raw = score_triples(tri, rows)
        cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
        fm = score_triples(cal, rows)
        grid.append({"w_knn": float(w), "raw": round(raw["score"], 5),
                     "cal": round(fm["score"], 5), "mae": round(fm["mae"], 5),
                     "cov": round(fm["coverage"], 3), "width": round(fm["width"], 3)})
        print(f"[{tag}] blend w={w:.2f}: raw={raw['score']:.5f} cal={fm['score']:.5f}",
              flush=True)
        if best is None or fm["score"] < best["cal"]:
            best = grid[-1]
    result = {"emb": args.emb, "tag": tag,
              "knn_raw": {k: round(v, 5) for k, v in knn_raw.items()},
              "lgb_knnfeat_raw": {k: round(v, 5) for k, v in lgb_raw.items()},
              "lgb_knnfeat_lambda": {k: round(v, 5) for k, v in single.items()},
              "blend_grid": grid, "blend_best": best,
              "seconds": time.time() - t0}
    out = HERE / f"recon_knnfeat2_{tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
