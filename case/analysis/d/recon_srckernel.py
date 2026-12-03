"""Разведка D (d5-гипотеза №3): kNN с ЯДРОМ ИСТОЧНИКА — признаки в LGB + бленд + λ.

Механизм: основная масса ошибки d4 — чатовые источники (Alpaca 1.235 / ShareGPT
1.221 / Dolly 1.075 по CV): семантически однородные окрестности kNN замусорены
чужими источниками с другими профилями длины. Вес соседя *= match^exp, где
match = p(источник строки == источник соседа) по OOF-вероятностям LR (у соседа —
истинный источник train, у строки — предсказанный кросс-фитом; как у λ, честно).
Ветка kNN+λ: 0.94676 -> 0.92582 при exp=0.4 (sweep). Гипотеза: в конвейере d4
(признаки + бленд w + λ) эффект >= 0.005 к 0.89732.

Запуск (harness-venv, 4 потока, один тяжёлый процесс):
  .../.venv/bin/python cases/ar09/analysis/d/recon_srckernel.py
"""
from __future__ import annotations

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
from common_d import B_AN, C_AN, HERE, load_cache, score_triples  # noqa: E402
from features import row_features  # noqa: E402
from recon_knnfeat import LGB_PARAMS, N_SVD, ROUNDS, VECTORIZER_KWARGS  # noqa: E402
from recon_knnfeat2 import src_bucket_lambda  # noqa: E402
from recon_lambda import make_flat  # noqa: E402

MAX_ANS = 30
K, KERNEL_TAU, TAU_LEN = 50, 0.10, 0.5
SRC_EXP = 0.4
W_GRID = np.round(np.arange(0.05, 0.41, 0.05), 3)


def build_oof_src(emb_name: str = "emb_ens-bge-e5-ms256.npy") -> tuple[np.ndarray, np.ndarray]:
    """OOF kNN с ядром источника: (тройки (n,3), признаки (n,6)); соседи чужих фолдов."""
    cache = load_cache()
    rows, prompts = cache["rows"], cache["prompts"]
    pidx, models = cache["pidx"], cache["models"]
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    probas = np.load(B_AN / "lr_proba_all.npy")
    pair, pair_tok, pair_src = {}, {}, {}
    prompt_fold = np.zeros(len(prompts), dtype=np.int64)
    for r in rows:
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        pair[key] = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        pair_src[key] = sources.index(r["source"])
        prompt_fold[key[0]] = r["fold"]
    emb = np.load(C_AN / emb_name).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    row_of_pair: dict[tuple[int, int], list[int]] = {}
    row_src_proba: dict[tuple[int, int], np.ndarray] = {}
    for i, r in enumerate(rows):
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        row_of_pair.setdefault(key, []).append(i)
        row_src_proba[key] = probas[i]

    oof = np.zeros((len(rows), 3), dtype=np.float64)
    feats = np.zeros((len(rows), 6), dtype=np.float64)
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair if mm == m), dtype=np.int64)
        pool_values = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_base = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_logtok = np.zeros(len(have), dtype=np.float64)
        pool_src = np.zeros(len(have), dtype=np.int64)
        for i, p in enumerate(have):
            ys = pair[(int(p), m)]
            pool_values[i, :len(ys)] = ys
            pool_base[i, :len(ys)] = 1.0 / len(ys)
            pool_logtok[i] = pair_tok[(int(p), m)]
            pool_src[i] = pair_src[(int(p), m)]
        emb_m = np.ascontiguousarray(emb[have])
        for f in range(5):
            pool = np.flatnonzero(prompt_fold[have] != f)
            quer = np.flatnonzero(prompt_fold[have] == f)
            if len(quer) == 0:
                continue
            sims = emb_m[quer] @ emb_m[pool].T
            kk = min(200, len(pool))
            part_ix = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            rowsort = np.take_along_axis(sims, part_ix, axis=1)
            order = np.argsort(-rowsort, axis=1, kind="stable")
            top_pos = np.take_along_axis(part_ix, order, axis=1)
            top_sim = np.take_along_axis(rowsort, order, axis=1)
            pos = top_pos[:, :K]
            s = top_sim[:, :K].astype(np.float64)
            w = np.exp((s - s[:, :1]) / KERNEL_TAU)
            pl_logtok = pool_logtok[pool]
            dl = np.abs(pl_logtok[pos] - pool_logtok[quer][:, None])
            wf = w * np.exp(-dl / TAU_LEN)
            q_prob = np.stack([row_src_proba[(int(have[q]), m)] for q in quer])
            match = np.take_along_axis(q_prob, pool_src[pool][pos], axis=1)
            wf = wf * match ** SRC_EXP
            v = pool_values[pool][pos]
            bw = pool_base[pool][pos] * wf[..., None]
            v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
            sorted_ix = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, sorted_ix, axis=1)
            cw = np.cumsum(np.take_along_axis(bw, sorted_ix, axis=1), axis=1)
            total = cw[:, -1:]
            out = []
            for q in (0.1, 0.5, 0.9):
                hit = cw >= q * total
                pp = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
                out.append(np.take_along_axis(vs, pp[:, None], axis=1)[:, 0])
            block = np.stack([np.clip(out[0], 0.0, None), out[1], out[2],
                              s[:, 0], dl.mean(axis=1), wf.mean(axis=1)], axis=1)
            for j, qi in enumerate(quer):
                for i in row_of_pair[(int(have[qi]), m)]:
                    oof[i] = block[j, :3]
                    feats[i] = block[j]
    return oof, feats


def main() -> None:
    t0 = time.time()
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)

    knn, feats = build_oof_src()
    np.save(HERE / "oof_knn_srckernel.npy", knn)
    np.save(HERE / "oof_knn_feats_srckernel.npy", feats)
    raw = score_triples(knn, rows)
    print(f"src-kernel kNN raw CV={raw['score']:.5f} mae={raw['mae']:.5f} "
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
    print(f"features: {x_base.shape[1]} ({time.time() - t0:.0f}s)", flush=True)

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
        print(f"fold {fold}: raw={fm['score']:.4f} mae={fm['mae']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    np.save(HERE / "oof_lgb_srckernel.npy", oof)
    lgb_raw = score_triples(oof, rows)
    print(f"LGB+srcKNNfeats raw CV={lgb_raw['score']:.5f} mae={lgb_raw['mae']:.5f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    grid = []
    best = None
    for w in W_GRID:
        tri = w * knn + (1.0 - w) * oof
        tri.sort(axis=1)
        cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
        fm = score_triples(cal, rows)
        grid.append({"w_knn": float(w), "raw": round(score_triples(tri, rows)["score"], 5),
                     "cal": round(fm["score"], 5), "mae": round(fm["mae"], 5),
                     "cov": round(fm["coverage"], 3), "width": round(fm["width"], 3)})
        print(f"blend w={w:.2f}: raw={grid[-1]['raw']:.5f} cal={fm['score']:.5f}", flush=True)
        if best is None or fm["score"] < best["cal"]:
            best = grid[-1]
    result = {"src_exp": SRC_EXP,
              "knn_raw": {k: round(v, 5) for k, v in raw.items()},
              "lgb_knnfeat_raw": {k: round(v, 5) for k, v in lgb_raw.items()},
              "blend_grid": grid, "blend_best": best,
              "seconds": time.time() - t0}
    out = HERE / "recon_srckernel.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
