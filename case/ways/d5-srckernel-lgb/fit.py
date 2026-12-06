"""Пересчёт артефактов d5-srckernel-lgb из train (детерминированный).

Как d4-knnfeat-lgb (6 kNN-признаков В LightGBM + бленд с kNN-тройками w=0.25 +
λ «источник × терциль»), но kNN-вес соседя домножается на ядро источника:
w *= match^0.4, match = p(источник строки == источник соседя) — у строки
OOF-вероятности TF-IDF+LR (кросс-фит), у соседа истинный источник train.
Пайплайн (обучение на train разрешено условиями; meta источников — только train):
1) Эмбеддинги уникальных промптов (bge+e5 @256, e5 с "query: ") -> emb.npy (fp16);
   таблица пар «запрос × модель» -> pairs.npz.
2) TF-IDF+LR классификатор источника: глобальный -> vocab/idf/coef/intercept;
   покфолдный кросс-фит -> OOF-вероятности (признаки src_* и настройка λ).
3) Честный 5-fold family-CV kNN-ПРИЗНАКОВ (k=50, ядро exp10 × ядро длины 0.5):
   для каждой строки — lo/pred/hi соседей, s_max, mean|Δlog1p(input_tokens)|,
   mean weight — соседи только из чужих фолдов.
4) Честный 5-fold family-CV LightGBM quantile (конфиг b3 D1; признаки: 70 базовых
   + src_* + 6 kNN-признаков + model_code + SVD100 над TF-IDF; TF-IDF+SVD в каждом
   фолде — только на 4 фолдах) -> LGB-OOF и честный CV.
5) Смесь OOF с kNN-тройками: tri = w·kNN + (1−w)·LGB (w — сетка на OOF);
   λ-калибровка «источник × терциль pred» честно покфолдно; продакшн-таблицы по всем OOF.
6) Финальные 3 бустера на всём train (kNN-признаки — честные OOF; SVD100 на всём
   train) -> model_{lo,pred,hi}.txt.

Запуск (harness-venv):
ARENA_MODELS_DIR=~/arena-ar09-c1-analysis/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .../cases/ar09/harness/.venv/bin/python cases/ar09/ways/d5-srckernel-lgb/fit.py \
  --train /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_TRAIN = Path("/home/egor/study/agents/project/arena-main/cases/ar09"
                      "/dataset/data/castillo.train.jsonl")
EMB_MODELS = [
    ("bge-small-en-v1.5", "", 256),
    ("multilingual-e5-small", "query: ", 256),
]
K, KERNEL_TAU, TAU_LEN = 50, 0.10, 0.5
SRC_EXP = 0.4  # ядро источника: w *= match^exp (sweep в findings D)
W_KNN = 0.25  # сетка на OOF (recon_srckernel: плато 0.20–0.25, лучший 0.25)
MAX_ANS = 30
GRID = np.round(np.arange(0.6, 2.01, 0.05), 3)
W_GRID = np.round(np.arange(0.05, 0.41, 0.05), 3)
N_BUCKETS = 3
MIN_CELL = 300
N_SVD = 100
LGB_PARAMS = dict(objective="quantile", alpha=0.0, learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, num_threads=4, verbose=-1, seed=17)
ROUNDS = 400
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                         lowercase=True, strip_accents="unicode")


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def score_triples(oof: np.ndarray, rows: list[dict]) -> dict:
    loss_sum = mae_sum = cov_sum = width_sum = 0.0
    for i, r in enumerate(rows):
        ys = np.log1p(np.asarray(r["outputs"], dtype=np.float64))
        lo, p, hi = oof[i]
        u_lo, u_hi = ys - lo, ys - hi
        loss_sum += float(np.mean(np.abs(ys - p)
                                  + 2 * np.maximum(0.1 * u_lo, -0.9 * u_lo)
                                  + 2 * np.maximum(0.9 * u_hi, -0.1 * u_hi)))
        mae_sum += float(np.mean(np.abs(ys - p)))
        cov_sum += float(np.mean((ys >= lo) & (ys <= hi)))
        width_sum += hi - lo
    n = len(rows)
    return {"score": loss_sum / n, "mae": mae_sum / n, "coverage": cov_sum / n,
            "width": width_sum / n, "rows": n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    t0 = time.time()

    rows = []
    with args.train.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append({
                "id": rec["id"],
                "prompt": rec["input"]["prompt"],
                "prompt_id": rec["meta"]["prompt_id"],
                "model": rec["input"]["model"],
                "input_tokens": int(rec["input"]["input_tokens"]),
                "outputs": rec["reference"]["output_tokens"],
                "source": rec["meta"]["source"],
                "family": rec["meta"]["family"],
                "fold": fold_of_family(rec["meta"]["family"]),
            })
    folds = np.array([r["fold"] for r in rows])
    sources = sorted({r["source"] for r in rows})
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    models = sorted({r["model"] for r in rows})
    model_code = {m: i for i, m in enumerate(models)}
    prompts_sorted = sorted({r["prompt_id"] for r in rows})
    pidx = {p: i for i, p in enumerate(prompts_sorted)}
    texts = {}
    for r in rows:
        texts.setdefault(r["prompt_id"], r["prompt"])
        assert texts[r["prompt_id"]] == r["prompt"]
    texts_rows = [r["prompt"] for r in rows]
    print(f"rows={len(rows)} prompts={len(prompts_sorted)} models={len(models)} "
          f"sources={len(sources)} ({time.time() - t0:.0f}s)", flush=True)

    # 1) Эмбеддинги уникальных промптов.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    models_dir = os.environ["ARENA_MODELS_DIR"]
    parts = []
    for name, prefix, max_seq in EMB_MODELS:
        st = SentenceTransformer(os.path.join(models_dir, name), device="cpu")
        st.max_seq_length = max_seq
        part = st.encode([prefix + texts[p] for p in prompts_sorted], batch_size=64,
                         convert_to_numpy=True, show_progress_bar=False,
                         normalize_embeddings=True)
        part = np.asarray(part, dtype=np.float32)
        part /= np.linalg.norm(part, axis=1, keepdims=True) + 1e-12
        parts.append(part)
        del st
        print(f"embedded {name} ({time.time() - t0:.0f}s)", flush=True)
    emb = np.concatenate(parts, axis=1) / np.sqrt(float(len(parts)))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    np.save(HERE / "emb.npy", np.asarray(emb, dtype=np.float16))

    pair_keys = sorted({(pidx[r["prompt_id"]], models.index(r["model"])) for r in rows})
    outputs: dict[tuple[int, int], list[int]] = {}
    ptoks: dict[tuple[int, int], int] = {}
    psrcs: dict[tuple[int, int], int] = {}
    for r in rows:
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        outputs.setdefault(key, []).extend(int(v) for v in r["outputs"])
        if key in ptoks:
            assert ptoks[key] == r["input_tokens"], f"input_tokens расходится у пары {key}"
        else:
            ptoks[key] = r["input_tokens"]
        psrcs.setdefault(key, sources.index(r["source"]))
    flat_vals, offsets = [], [0]
    for key in pair_keys:
        flat_vals.extend(outputs[key])
        offsets.append(len(flat_vals))
    np.savez_compressed(
        HERE / "pairs.npz",
        pidx=np.array([p for p, _ in pair_keys], dtype=np.int32),
        midx=np.array([m for _, m in pair_keys], dtype=np.int32),
        offsets=np.array(offsets, dtype=np.int64),
        values=np.array(flat_vals, dtype=np.uint16),
        ptok=np.array([ptoks[key] for key in pair_keys], dtype=np.uint32),
        psrc=np.array([psrcs[key] for key in pair_keys], dtype=np.int32))
    print(f"pairs={len(pair_keys)} ({time.time() - t0:.0f}s)", flush=True)

    # 2) Классификатор источника: глобальный + кросс-фит.
    vec = TfidfVectorizer(**VECTORIZER_KWARGS)
    m_full = vec.fit_transform(texts_rows)
    clf = LogisticRegression(C=10.0, max_iter=2000)
    clf.fit(m_full, [r["source"] for r in rows])
    assert list(clf.classes_) == sources
    vocab_list = [t for t, i in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])]
    (HERE / "vocab.json").write_text(json.dumps(vocab_list, ensure_ascii=False))
    np.save(HERE / "idf.npy", np.asarray(vec.idf_, dtype=np.float64))
    np.save(HERE / "coef.npy", np.asarray(clf.coef_, dtype=np.float64))
    np.save(HERE / "intercept.npy", np.asarray(clf.intercept_, dtype=np.float64))
    print(f"classifier in_sample={clf.score(m_full, [r['source'] for r in rows]):.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    probas = np.zeros((len(rows), len(sources)))
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        vec_f = TfidfVectorizer(**VECTORIZER_KWARGS)
        x_f = vec_f.fit_transform([texts_rows[i] for i in tr])
        clf_f = LogisticRegression(C=10.0, max_iter=2000)
        clf_f.fit(x_f, [rows[i]["source"] for i in tr])
        assert list(clf_f.classes_) == sources
        probas[te] = clf_f.predict_proba(vec_f.transform([texts_rows[i] for i in te]))
    oof_acc = float(np.mean(np.argmax(probas, axis=1) == true_s))
    print(f"source cross-fit accuracy={oof_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # 3) kNN-OOF-ПРИЗНАКИ (соседи только из чужих фолдов): 6 колонок;
    #    ядро источника: w *= match^SRC_EXP, match = p(src строки == src соседя).
    pair, pair_tok, pair_src = {}, {}, {}
    prompt_fold = np.zeros(len(prompts_sorted), dtype=np.int64)
    row_of_pair: dict[tuple[int, int], list[int]] = {}
    row_src_proba: dict[tuple[int, int], np.ndarray] = {}
    for i, r in enumerate(rows):
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        row_src_proba.setdefault(key, probas[i])
        pair[key] = np.sort(np.log1p(np.asarray(outputs[key], dtype=np.float64)))
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        pair_src[key] = psrcs[key]
        prompt_fold[key[0]] = r["fold"]
        row_of_pair.setdefault(key, []).append(i)
    oof_knn = np.zeros((len(rows), 3), dtype=np.float64)
    knn_feats = np.zeros((len(rows), 6), dtype=np.float64)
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
                    oof_knn[i] = block[j, :3]
                    knn_feats[i] = block[j]
    knn_cv = score_triples(oof_knn, rows)
    print(f"kNN-OOF raw CV={knn_cv['score']:.5f} mae={knn_cv['mae']:.5f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 4) LGB-OOF с kNN-признаками (TF-IDF+SVD только на 4 фолдах).
    feature_rows = []
    for i, r in enumerate(rows):
        feats = runtime.row_features(r["prompt"], r["model"], r["input_tokens"])
        feats.pop("model")
        feats.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(sources)})
        feats.update({"knn_lo": float(knn_feats[i, 0]), "knn_pred": float(knn_feats[i, 1]),
                      "knn_hi": float(knn_feats[i, 2]), "knn_smax": float(knn_feats[i, 3]),
                      "knn_dlog": float(knn_feats[i, 4]), "knn_wmean": float(knn_feats[i, 5])})
        feature_rows.append(feats)
    base_names = sorted(feature_rows[0])
    x_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                       for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32)
    names = base_names + ["model_code"]
    row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                              for i, r in enumerate(rows)])
    y_all = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in rows])
    oof_lgb = np.zeros((len(rows), 3), dtype=np.float64)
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
        oof_lgb[te_rows] = pred
        fm = score_triples(pred, [rows[i] for i in te_rows])
        print(f"lgb fold {fold}: raw={fm['score']:.4f} mae={fm['mae']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    lgb_cv = score_triples(oof_lgb, rows)
    print(f"LGB+kNNfeats raw CV={lgb_cv['score']:.5f} mae={lgb_cv['mae']:.5f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    n = len(rows)
    y_flat = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w_flat = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"]))
                             for r in rows])
    row_flat = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                               for i, r in enumerate(rows)])

    def fit_side(oof: np.ndarray, g: np.ndarray, side: str) -> float:
        boundary_col = 0 if side == "lo" else 2
        q = 0.1 if side == "lo" else 0.9
        q2 = 0.9 if side == "lo" else 0.1
        mask = np.isin(row_flat, g)
        y, w = y_flat[mask], w_flat[mask]
        local = np.searchsorted(g, row_flat[mask])
        pred, boundary = oof[g, 1], oof[g, boundary_col]
        best_lam, best_val = None, None
        for cand in GRID:
            v = (pred + cand * (boundary - pred) if side == "hi"
                 else pred - cand * (pred - boundary))
            u = y - v[local]
            val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
            if best_val is None or val < best_val:
                best_lam, best_val = float(cand), val
        return best_lam

    def fit_tables(oof: np.ndarray, tr: np.ndarray, bucket_of: np.ndarray) -> dict:
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), N_BUCKETS), np.nan)
            for s in range(len(sources)):
                for b in range(N_BUCKETS):
                    g = tr[(true_s[tr] == s) & (bucket_of[tr] == b)]
                    if len(g) < MIN_CELL:
                        continue
                    tab[s, b] = fit_side(oof, g, side)
            for s in range(len(sources)):
                ok = ~np.isnan(tab[s])
                if ok.any() and not ok.all():
                    tab[s] = np.where(ok, tab[s], float(np.mean(tab[s][ok])))
            nans = np.isnan(tab[:, 0])
            if nans.any():
                tab[nans] = np.nanmean(tab, axis=0)
            tabs[side] = tab
        return tabs

    def honest_lambda(oof: np.ndarray) -> tuple[np.ndarray, dict]:
        cal = oof.copy()
        per_fold = {}
        for fold in range(5):
            te = np.where(folds == fold)[0]
            tr = np.where(folds != fold)[0]
            edges = np.quantile(oof[tr, 1], np.linspace(1.0 / N_BUCKETS,
                                                        1.0 - 1.0 / N_BUCKETS, N_BUCKETS - 1))
            bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
            tabs = fit_tables(oof, tr, bucket_of)
            lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket_of[te]]
            lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket_of[te]]
            cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
            cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
            fm = score_triples(cal[te], [rows[i] for i in te])
            per_fold[fold] = {k: round(v, 5) for k, v in fm.items()}
        return cal, per_fold

    # 5) Сетка веса смеси w на OOF + честная λ; сравнение с одиночной LGB+λ.
    single_cal, single_folds = honest_lambda(oof_lgb)
    single = score_triples(single_cal, rows)
    print(f"LGB+kNNfeats + λ honest CV={single['score']:.5f} mae={single['mae']:.5f} "
          f"cov={single['coverage']:.3f} width={single['width']:.3f}", flush=True)

    blend_grid = []
    for w in W_GRID:
        tri = w * oof_knn + (1.0 - w) * oof_lgb
        tri.sort(axis=1)
        cal, _ = honest_lambda(tri)
        fm = score_triples(cal, rows)
        blend_grid.append({"w_knn": float(w), "raw": round(score_triples(tri, rows)["score"], 5),
                           "cal": round(fm["score"], 5), "mae": round(fm["mae"], 5)})
        print(f"blend w={w:.2f}: cal={fm['score']:.5f}", flush=True)

    oof = W_KNN * oof_knn + (1.0 - W_KNN) * oof_lgb
    oof.sort(axis=1)
    blend_raw = score_triples(oof, rows)
    cal, cal_folds = honest_lambda(oof)
    cal_honest = score_triples(cal, rows)
    expected = 0.0
    for f in range(5):
        te = np.where(folds == f)[0]
        fm = score_triples(cal[te], [rows[i] for i in te])
        expected += fm["score"] * fm["rows"]
    expected /= n
    assert abs(cal_honest["score"] - expected) < 1e-9, (cal_honest["score"], expected)
    assert 0.87 < cal_honest["score"] < 0.91, cal_honest["score"]
    print(f"BLEND(w={W_KNN}) raw CV={blend_raw['score']:.5f} mae={blend_raw['mae']:.5f} | "
          f"src-bucket λ honest CV={cal_honest['score']:.5f} mae={cal_honest['mae']:.5f} "
          f"cov={cal_honest['coverage']:.3f} width={cal_honest['width']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    prod_edges = np.quantile(oof[:, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
    prod_bucket = np.searchsorted(prod_edges, oof[:, 1], side="right")
    prod_tabs = fit_tables(oof, np.arange(n), prod_bucket)

    # Фолбэк-квантили (взвешенные, вес ответа 1/k — как в метрике).
    def quantiles(sel_rows):
        vals = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64))
                               for r in sel_rows])
        ws = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"]))
                             for r in sel_rows])
        order = np.argsort(vals, kind="stable")
        v, cw = vals[order], np.cumsum(ws[order])
        return [int(round(float(np.expm1(v[min(np.searchsorted(cw, q * cw[-1], side="left"),
                                                len(v) - 1)]))))
                for q in (0.1, 0.5, 0.9)]

    # 6) Финальные бустера на всём train (kNN-признаки — честные OOF).
    svd = TruncatedSVD(n_components=N_SVD, random_state=17)
    z_full = svd.fit_transform(m_full).astype(np.float32)
    x_full = np.concatenate([x_base, z_full], axis=1)
    dtrain = lgb.Dataset(x_full[row_idx], label=y_all, weight=w_all,
                         feature_name=names + [f"svd{i}" for i in range(N_SVD)],
                         categorical_feature=["model_code"], free_raw_data=False)
    for name, alpha in (("lo", 0.1), ("pred", 0.5), ("hi", 0.9)):
        booster = lgb.train({**LGB_PARAMS, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
        booster.save_model(str(HERE / f"model_{name}.txt"), num_iteration=ROUNDS)
    np.save(HERE / "svd_components.npy", svd.components_.astype(np.float32))
    print(f"final boosters saved ({time.time() - t0:.0f}s)", flush=True)

    params = {
        "candidate": "d5-srckernel-lgb",
        "emb_models": [n for n, _, _ in EMB_MODELS],
        "emb_prefixes": {n: p for n, p, _ in EMB_MODELS},
        "emb_max_seq": {n: s for n, _, s in EMB_MODELS},
        "dim": int(emb.shape[1]), "n_prompts": len(prompts_sorted), "n_pairs": len(pair_keys),
        "k": K, "kernel_tau": KERNEL_TAU, "tau_len": TAU_LEN, "src_exp": SRC_EXP,
        "w_knn": W_KNN,
        "models": models, "classes": sources,
        "feature_names": names + [f"svd{i}" for i in range(N_SVD)],
        "bucket_edges": [float(e) for e in prod_edges],
        "lam_lo_table": prod_tabs["lo"].tolist(),
        "lam_hi_table": prod_tabs["hi"].tolist(),
        "lgb_params": {**LGB_PARAMS, "rounds": ROUNDS},
        "svd_components": N_SVD,
        "classifier_cross_fit_accuracy": oof_acc,
        "internal_cv": {
            "knn_raw": {k: round(v, 5) for k, v in knn_cv.items()},
            "lgb_knnfeat_raw": {k: round(v, 5) for k, v in lgb_cv.items()},
            "lgb_knnfeat_lambda_honest": {"total": {k: round(v, 5) for k, v in single.items()},
                                          "per_fold": single_folds},
            "blend_grid": blend_grid,
            "blend_raw": {k: round(v, 5) for k, v in blend_raw.items()},
            "blend_src_bucket_lambda_honest": {"total": {k: round(v, 5)
                                                         for k, v in cal_honest.items()},
                                               "per_fold": cal_folds},
        },
        "global_quantiles_tokens": quantiles(rows),
        "train_source": str(args.train),
    }
    (HERE / "params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    print(f"params.json saved, total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
