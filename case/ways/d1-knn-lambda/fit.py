"""Пересчёт артефактов d1-knn-lambda из train-данных (детерминированный).

Пайплайн (обучение на train разрешено условиями кейса; meta источников — только train):
1) Эмбеддинги уникальных промптов: MiniLM+bge+e5 из образца runner, все max_seq 256
   (e5 с префиксом "query: "), нормированные части конкатенируются / sqrt(3) -> emb.npy (fp16).
2) Таблица пар «запрос × модель»: answers + input_tokens -> pairs.npz.
3) TF-IDF (уни+биграммы, sublinear, min_df=3, max 300k) + LogisticRegression(C=10)
   классификатор источника по тексту (на решении источник не передаётся):
   глобальный — экспорт vocab/idf/coef/intercept для solve; покфолдный кросс-фит —
   OOF-вероятности для настройки λ.
4) Честный 5-fold family-CV kNN (fold = sha256("ar09-c1-cv:"+family)%5; соседи только
   из чужих фолдов): k=50, ядро exp10 × ядро длины tau_len=0.5 -> OOF-тройки.
5) λ-калибровка «источник × терциль pred»: λ(x) = Σ_s p_s(x)·λ[s, b(x)], честно
   покфолдно (таблицы и границы терцилей фолда — на OOF чужих фолдов); продакшн-таблицы
   по всем OOF -> params.json.
6) Фолбэк-квантили по модели и глобальные (взвешенные, вес ответа 1/k).

Запуск (harness-venv):
ARENA_MODELS_DIR=~/arena-ar09-c1-analysis/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .../cases/ar09/harness/.venv/bin/python cases/ar09/ways/d1-knn-lambda/fit.py \
  --train /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_TRAIN = Path("/home/egor/study/agents/project/arena-main/cases/ar09"
                      "/dataset/data/castillo.train.jsonl")
EMB_MODELS = [
    ("all-MiniLM-L6-v2", "", 256),
    ("bge-small-en-v1.5", "", 256),
    ("multilingual-e5-small", "query: ", 256),
]
K, KERNEL_TAU, TAU_LEN = 50, 0.10, 0.5
MAX_ANS = 30
GRID = np.round(np.arange(0.6, 2.01, 0.05), 3)
N_BUCKETS = 3
MIN_CELL = 300
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                         lowercase=True, strip_accents="unicode")


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="stable")
    v, cw = values[order], np.cumsum(weights[order])
    return float(v[min(np.searchsorted(cw, q * cw[-1], side="left"), len(v) - 1)])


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
    prompts_sorted = sorted({r["prompt_id"] for r in rows})
    pidx = {p: i for i, p in enumerate(prompts_sorted)}
    models = sorted({r["model"] for r in rows})
    texts = {}
    for r in rows:
        texts.setdefault(r["prompt_id"], r["prompt"])
        assert texts[r["prompt_id"]] == r["prompt"]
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
        texts_list = [prefix + texts[p] for p in prompts_sorted]
        part = st.encode(texts_list, batch_size=64, convert_to_numpy=True,
                         show_progress_bar=False, normalize_embeddings=True)
        part = np.asarray(part, dtype=np.float32)
        part /= np.linalg.norm(part, axis=1, keepdims=True) + 1e-12
        parts.append(part)
        del st
        print(f"embedded {name} ({time.time() - t0:.0f}s)", flush=True)
    emb = np.concatenate(parts, axis=1) / np.sqrt(float(len(parts)))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    np.save(HERE / "emb.npy", np.asarray(emb, dtype=np.float16))

    # 2) Таблица пар.
    pair_keys = sorted({(pidx[r["prompt_id"]], models.index(r["model"])) for r in rows})
    outputs: dict[tuple[int, int], list[int]] = {}
    ptoks: dict[tuple[int, int], int] = {}
    for r in rows:
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        outputs.setdefault(key, []).extend(int(v) for v in r["outputs"])
        if key in ptoks:
            assert ptoks[key] == r["input_tokens"], f"input_tokens расходится у пары {key}"
        else:
            ptoks[key] = r["input_tokens"]
    flat, offsets = [], [0]
    for key in pair_keys:
        flat.extend(outputs[key])
        offsets.append(len(flat))
    np.savez_compressed(
        HERE / "pairs.npz",
        pidx=np.array([p for p, _ in pair_keys], dtype=np.int32),
        midx=np.array([m for _, m in pair_keys], dtype=np.int32),
        offsets=np.array(offsets, dtype=np.int64),
        values=np.array(flat, dtype=np.uint16),
        ptok=np.array([ptoks[key] for key in pair_keys], dtype=np.uint32))
    print(f"pairs={len(pair_keys)} ({time.time() - t0:.0f}s)", flush=True)

    # 3) Классификатор источника: глобальный + покфолдный кросс-фит.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts_rows = [r["prompt"] for r in rows]
    vec = TfidfVectorizer(**VECTORIZER_KWARGS)
    m_full = vec.fit_transform(texts_rows)
    clf = LogisticRegression(C=10.0, max_iter=2000)
    clf.fit(m_full, [r["source"] for r in rows])
    assert list(clf.classes_) == sources
    vocab_index = dict(vec.vocabulary_)
    vocab_list = [t for t, i in sorted(vocab_index.items(), key=lambda kv: kv[1])]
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

    # 4) Честный 5-fold kNN-OOF (соседи только из чужих фолдов).
    pair, pair_tok = {}, {}
    prompt_fold = np.zeros(len(prompts_sorted), dtype=np.int64)
    row_of_pair: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rows):
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        pair[key] = np.sort(np.log1p(np.asarray(outputs[key], dtype=np.float64)))
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        prompt_fold[key[0]] = r["fold"]
        row_of_pair.setdefault(key, []).append(i)
    oof = np.zeros((len(rows), 3), dtype=np.float64)
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair if mm == m), dtype=np.int64)
        pool_values = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_base = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_logtok = np.zeros(len(have), dtype=np.float64)
        for i, p in enumerate(have):
            ys = pair[(int(p), m)]
            pool_values[i, :len(ys)] = ys
            pool_base[i, :len(ys)] = 1.0 / len(ys)
            pool_logtok[i] = pair_tok[(int(p), m)]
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
            w = w * np.exp(-dl / TAU_LEN)
            v = pool_values[pool][pos]
            bw = pool_base[pool][pos] * w[..., None]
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
            tri = np.stack(out, axis=1)
            for j, qi in enumerate(quer):
                for i in row_of_pair[(int(have[qi]), m)]:
                    oof[i] = tri[j]
    raw_cv = score_triples(oof, rows)
    print(f"kNN-OOF raw CV={raw_cv['score']:.5f} mae={raw_cv['mae']:.5f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 5) λ-калибровка «источник × терциль pred» — честно покфолдно + продакшн.
    n = len(rows)
    y_flat = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w_flat = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in rows])
    row_flat = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                               for i, r in enumerate(rows)])

    def fit_side(g: np.ndarray, side: str) -> float:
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

    def fit_tables(tr: np.ndarray, bucket_of: np.ndarray | None) -> dict:
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), N_BUCKETS), np.nan)
            for s in range(len(sources)):
                for b in range(N_BUCKETS):
                    if bucket_of is None:
                        g = tr[true_s[tr] == s]
                        use_b = 0
                    else:
                        g = tr[(true_s[tr] == s) & (bucket_of[tr] == b)]
                        use_b = b
                    if len(g) < MIN_CELL:
                        continue
                    tab[s, use_b] = fit_side(g, side)
            for s in range(len(sources)):
                ok = ~np.isnan(tab[s])
                if ok.any() and not ok.all():
                    tab[s] = np.where(ok, tab[s], float(np.mean(tab[s][ok])))
            nans = np.isnan(tab[:, 0])
            if nans.any():
                tab[nans] = np.nanmean(tab, axis=0)
            tabs[side] = tab
        return tabs

    cal_folds = {}
    cal_folds_raw = {}
    cal = oof.copy()
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
        bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
        tabs = fit_tables(tr, bucket_of)
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket_of[te]]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket_of[te]]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
        fm = score_triples(cal[te], [rows[i] for i in te])
        cal_folds[fold] = {k: round(v, 5) for k, v in fm.items()}
        cal_folds_raw[fold] = fm
    cal_honest = score_triples(cal, rows)
    expected = sum(cal_folds_raw[f]["score"] * cal_folds_raw[f]["rows"]
                   for f in cal_folds_raw) / n
    assert abs(cal_honest["score"] - expected) < 1e-9, (cal_honest["score"], expected)
    assert 0.93 < cal_honest["score"] < 0.96, cal_honest["score"]
    print(f"src-bucket λ honest CV={cal_honest['score']:.5f} mae={cal_honest['mae']:.5f} "
          f"cov={cal_honest['coverage']:.3f} width={cal_honest['width']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    prod_edges = np.quantile(oof[:, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
    prod_bucket = np.searchsorted(prod_edges, oof[:, 1], side="right")
    prod_tabs = fit_tables(np.arange(n), prod_bucket)

    # 6) Фолбэк-квантили.
    def quantiles(sel_rows):
        vals = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64))
                               for r in sel_rows])
        ws = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"]))
                             for r in sel_rows])
        return [int(round(float(np.expm1(weighted_quantile(vals, ws, q)))))
                for q in (0.1, 0.5, 0.9)]

    by_model = {m: quantiles([r for r in rows if r["model"] == m]) for m in models}
    params = {
        "candidate": "d1-knn-lambda",
        "emb_models": [n for n, _, _ in EMB_MODELS],
        "emb_prefixes": {n: p for n, p, _ in EMB_MODELS},
        "emb_max_seq": {n: s for n, _, s in EMB_MODELS},
        "dim": int(emb.shape[1]), "n_prompts": len(prompts_sorted), "n_pairs": len(pair_keys),
        "k": K, "kernel_tau": KERNEL_TAU, "tau_len": TAU_LEN,
        "models": models, "classes": sources,
        "bucket_edges": [float(e) for e in prod_edges],
        "lam_lo_table": prod_tabs["lo"].tolist(),
        "lam_hi_table": prod_tabs["hi"].tolist(),
        "classifier_cross_fit_accuracy": oof_acc,
        "internal_cv": {
            "knn_raw": {k: round(v, 5) for k, v in raw_cv.items()},
            "src_bucket_lambda_honest": {"total": {k: round(v, 5) for k, v in cal_honest.items()},
                                         "per_fold": cal_folds},
        },
        "model_quantiles_tokens": by_model,
        "global_quantiles_tokens": quantiles(rows),
        "train_source": str(args.train),
    }
    (HERE / "params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    print(f"params.json saved, total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
