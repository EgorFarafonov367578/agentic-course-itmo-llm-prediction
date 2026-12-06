"""Разведка D (альтернативная d5-гипотеза): kNN-признаки по пулу ВСЕХ моделей.

Механизм: same-model kNN-тройка кодирует окрестность только своей модели; пул всех
моделей (топ-50 промптов по косинусу, все их пары, взвешенные ядром) даёт
модельно-агностичную «сложность промпта» — LGB может вычесть её из same-model
тройки (C оставлял кросс-медианы как признак именно гибриду D). Гипотеза: 3
дополнительных признака all_lo/all_pred/all_hi дают >=0.005 к 0.89732.

Честно: соседи — промпты чужих фолдов (та же схема); TF-IDF+SVD и бустеры в фолде
на 4 фолдах; бленд w=0.2 + честная λ. Контроль: emb из кэша C (как recon_knnfeat2).

Запуск (harness-venv, 4 потока, один тяжёлый процесс):
  .../.venv/bin/python cases/ar09/analysis/d/recon_allfeat.py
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
from recon_knnfeat import KERNEL_TAU, LGB_PARAMS, N_SVD, ROUNDS, TAU_LEN, VECTORIZER_KWARGS, K  # noqa: E402
from recon_knnfeat2 import src_bucket_lambda  # noqa: E402
from recon_lambda import make_flat  # noqa: E402

MAX_ANS = 30
W_BLEND = 0.20


def build_all_oof(k: int = K, tau_len: float = TAU_LEN,
                  emb_name: str = "emb_ens-bge-e5-ms256.npy") -> np.ndarray:
    """OOF all-models kNN-тройки: для строки пары (p, m) соседи — топ-k промптов
    чужих фолдов, в пуле все их пары (любая модель). (n, 3), log1p."""
    cache = load_cache()
    rows, prompts = cache["rows"], cache["prompts"]
    pidx, models = cache["pidx"], cache["models"]
    n_models = len(models)
    pair, pair_tok = {}, {}
    prompt_fold = np.zeros(len(prompts), dtype=np.int64)
    for r in rows:
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        pair[key] = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        prompt_fold[key[0]] = r["fold"]
    emb = np.load(C_AN / emb_name).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12

    n_prompts = len(prompts)
    pool_values = np.zeros((n_prompts, n_models * MAX_ANS), dtype=np.float64)
    pool_base = np.zeros((n_prompts, n_models * MAX_ANS), dtype=np.float64)
    pool_count = np.zeros(n_prompts, dtype=np.int64)
    pool_logtok = np.zeros(n_prompts, dtype=np.float64)
    for (p, m), ys in pair.items():
        a, b = pool_count[p] * MAX_ANS, pool_count[p] * MAX_ANS + len(ys)
        pool_values[p, a:b] = ys
        pool_base[p, a:b] = 1.0 / len(ys)
        pool_count[p] += 1
        pool_logtok[p] = pair_tok[(p, m)]

    row_of_pair: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rows):
        row_of_pair.setdefault((pidx[r["prompt_id"]], models.index(r["model"])), []).append(i)

    oof = np.zeros((len(rows), 3), dtype=np.float64)
    for f in range(5):
        pool = np.flatnonzero(prompt_fold != f)
        quer = np.flatnonzero(prompt_fold == f)
        if len(quer) == 0:
            continue
        sims = emb[quer] @ emb[pool].T
        kk = min(50, len(pool))
        part_ix = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        rowsort = np.take_along_axis(sims, part_ix, axis=1)
        order = np.argsort(-rowsort, axis=1, kind="stable")
        top_pos = np.take_along_axis(part_ix, order, axis=1)
        top_sim = np.take_along_axis(rowsort, order, axis=1)
        s = top_sim.astype(np.float64)
        w = np.exp((s - s[:, :1]) / KERNEL_TAU)
        q_logtok = pool_logtok[quer]
        dl = np.abs(pool_logtok[pool][top_pos] - q_logtok[:, None])
        wf = w * np.exp(-dl / tau_len)
        take = pool[top_pos]  # (nq, k) индексы промптов пула
        v = pool_values[take]
        bw = pool_base[take] * wf[..., None]
        v = v.reshape(len(take), -1)
        bw = bw.reshape(len(take), -1)
        sorted_ix = np.argsort(v, axis=1, kind="stable")
        vs = np.take_along_axis(v, sorted_ix, axis=1)
        cw = np.cumsum(np.take_along_axis(bw, sorted_ix, axis=1), axis=1)
        total = cw[:, -1:]
        out = []
        for q in (0.1, 0.5, 0.9):
            hit = cw >= q * total
            pp = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
            out.append(np.take_along_axis(vs, pp[:, None], axis=1)[:, 0])
        tri = np.stack(out, axis=1)
        for j, qi in enumerate(quer):
            for m in range(n_models):
                key = (int(qi), m)
                if key in row_of_pair:
                    for i in row_of_pair[key]:
                        oof[i] = tri[j]
        print(f"all-fold {f} done", flush=True)
    return oof


def main() -> None:
    t0 = time.time()
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)

    feats = np.load(HERE / "oof_knn_feats_2way.npy")
    knn = feats[:, :3].copy()
    all_oof = build_all_oof()
    np.save(HERE / "oof_all_models.npy", all_oof)
    all_raw = score_triples(all_oof, rows)
    print(f"all-models kNN raw CV={all_raw['score']:.5f} mae={all_raw['mae']:.5f} "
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
                  "knn_dlog": float(feats[i, 4]), "knn_wmean": float(feats[i, 5]),
                  "all_lo": float(all_oof[i, 0]), "all_pred": float(all_oof[i, 1]),
                  "all_hi": float(all_oof[i, 2])})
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
    np.save(HERE / "oof_lgb_allfeat.npy", oof)
    lgb_raw = score_triples(oof, rows)
    print(f"LGB+all-feats raw CV={lgb_raw['score']:.5f} mae={lgb_raw['mae']:.5f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    tri = W_BLEND * knn + (1.0 - W_BLEND) * oof
    tri.sort(axis=1)
    cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
    fm = score_triples(cal, rows)
    print(f"BLEND(w={W_BLEND}) + λ CV={fm['score']:.5f} mae={fm['mae']:.5f} "
          f"cov={fm['coverage']:.3f} width={fm['width']:.3f}", flush=True)

    out = {"all_raw": {k: round(v, 5) for k, v in all_raw.items()},
           "lgb_allfeat_raw": {k: round(v, 5) for k, v in lgb_raw.items()},
           "blend_lambda": {k: round(v, 5) for k, v in fm.items()},
           "w_blend": W_BLEND, "seconds": time.time() - t0}
    (HERE / "recon_allfeat.json").write_text(json.dumps(out, indent=2))
    print(f"saved recon_allfeat.json ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
