"""Shared cached features and scoring for AR-09/c2 experiments.

Everything is derived from the frozen train split and the control snapshot's
deterministic artifacts (frozen embeddings, pair table, source classifier,
kNN hyperparameters). The family-CV fold rule is the campaign rule.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[4]
TRAIN = ROOT / "cases/ar09/dataset/data/castillo.train.jsonl"
D5 = Path(os.environ.get("AR09_D5", "/tmp/ar09-c2-control-check"))
CACHE = Path(os.environ.get("AR09_C2_CACHE", "/tmp/ar09-c2-analysis"))
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(D5))
import runtime  # noqa: E402

K, KERNEL_TAU, TAU_LEN, SRC_EXP, MAX_ANS = 50, 0.10, 0.5, 0.4, 30
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3,
                         max_features=300000, lowercase=True, strip_accents="unicode")


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def load_rows() -> list[dict]:
    rows = []
    with TRAIN.open(encoding="utf-8") as fh:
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
                "outputs": [int(v) for v in rec["reference"]["output_tokens"]],
                "source": rec["meta"]["source"],
                "family": rec["meta"]["family"],
                "fold": fold_of_family(rec["meta"]["family"]),
            })
    return rows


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


def _source_probas(rows: list[dict], folds: np.ndarray, sources: list[str]) -> np.ndarray:
    path = CACHE / "source_probas.npy"
    if path.exists():
        return np.load(path)
    texts = [r["prompt"] for r in rows]
    out = np.zeros((len(rows), len(sources)), dtype=np.float64)
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        vec = TfidfVectorizer(**VECTORIZER_KWARGS)
        x = vec.fit_transform([texts[i] for i in tr])
        clf = LogisticRegression(C=10.0, max_iter=2000)
        clf.fit(x, [rows[i]["source"] for i in tr])
        assert list(clf.classes_) == sources
        out[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))
        print(f"source fold {fold} done", flush=True)
    np.save(path, out)
    return out


def build() -> None:
    rows = load_rows()
    folds = np.array([r["fold"] for r in rows], dtype=np.int64)
    sources = sorted({r["source"] for r in rows})
    models = sorted({r["model"] for r in rows})
    model_ix = {m: i for i, m in enumerate(models)}
    prompts_sorted = sorted({r["prompt_id"] for r in rows})
    pidx = {p: i for i, p in enumerate(prompts_sorted)}
    texts = {}
    for r in rows:
        texts.setdefault(r["prompt_id"], r["prompt"])
    prompt_text = [texts[p] for p in prompts_sorted]

    base_names: list[str] = []
    base_rows = []
    onehot = np.zeros((len(rows), len(models)), dtype=np.float32)
    for i, r in enumerate(rows):
        feats = runtime.row_features(r["prompt"], r["model"], r["input_tokens"])
        feats.pop("model", None)
        if not base_names:
            base_names = sorted(feats)
        base_rows.append([feats[k] for k in base_names])
        onehot[i, model_ix[r["model"]]] = 1.0
    base = np.asarray(base_rows, dtype=np.float32)
    print(f"base={base.shape} onehot={onehot.shape}", flush=True)

    probas = _source_probas(rows, folds, sources)
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)

    emb = np.load(D5 / "emb.npy").astype(np.float32)
    params = json.loads((D5 / "params.json").read_text())
    assert params["emb_models"] == ["bge-small-en-v1.5", "multilingual-e5-small"]
    pairs = np.load(D5 / "pairs.npz")
    pidx_arr = pairs["pidx"].astype(np.int64)
    midx_arr = pairs["midx"].astype(np.int64)
    offsets = pairs["offsets"].astype(np.int64)
    values = pairs["values"]
    ptok_arr = np.log1p(pairs["ptok"].astype(np.float64))
    psrc_arr = pairs["psrc"].astype(np.int64)

    pair_outputs: dict[tuple[int, int], list[float]] = {}
    pair_tok: dict[tuple[int, int], float] = {}
    pair_src: dict[tuple[int, int], int] = {}
    for j in range(len(pidx_arr)):
        key = (int(pidx_arr[j]), int(midx_arr[j]))
        a, b = int(offsets[j]), int(offsets[j + 1])
        pair_outputs[key] = np.sort(np.log1p(values[a:b].astype(np.float64))).tolist()
        pair_tok[key] = float(ptok_arr[j])
        pair_src[key] = int(psrc_arr[j])

    prompt_fold = np.zeros(len(prompts_sorted), dtype=np.int64)
    row_src_proba: dict[tuple[int, int], np.ndarray] = {}
    row_of_pair: dict[tuple[int, int], int] = {}
    for i, r in enumerate(rows):
        key = (pidx[r["prompt_id"]], model_ix[r["model"]])
        prompt_fold[key[0]] = r["fold"]
        row_src_proba.setdefault(key, probas[i])
        row_of_pair[key] = i

    knn_triples = np.zeros((len(rows), 3), dtype=np.float64)
    knn_feats = np.zeros((len(rows), 6), dtype=np.float64)
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair_outputs if mm == m), dtype=np.int64)
        pool_values = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_base = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_logtok = np.zeros(len(have), dtype=np.float64)
        pool_src = np.zeros(len(have), dtype=np.int64)
        for i, p in enumerate(have):
            ys = pair_outputs[(int(p), m)]
            pool_values[i, :len(ys)] = ys
            pool_base[i, :len(ys)] = 1.0 / len(ys)
            pool_logtok[i] = pair_tok[(int(p), m)]
            pool_src[i] = pair_src[(int(p), m)]
        emb_m = np.ascontiguousarray(emb[have])
        for fold in range(5):
            pool = np.flatnonzero(prompt_fold[have] != fold)
            quer = np.flatnonzero(prompt_fold[have] == fold)
            if len(quer) == 0 or len(pool) == 0:
                continue
            sims = emb_m[quer] @ emb_m[pool].T
            kk = min(200, len(pool))
            part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            rowsort = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-rowsort, axis=1, kind="stable")
            pos = np.take_along_axis(part, order, axis=1)[:, :K]
            s = np.take_along_axis(rowsort, order, axis=1)[:, :K].astype(np.float64)
            w = np.exp((s - s[:, :1]) / KERNEL_TAU)
            dl = np.abs(pool_logtok[pool][pos] - pool_logtok[quer][:, None])
            wf = w * np.exp(-dl / TAU_LEN)
            q_prob = np.stack([row_src_proba[(int(have[q]), m)] for q in quer])
            match = np.take_along_axis(q_prob, pool_src[pool][pos], axis=1)
            wf = wf * match ** SRC_EXP
            v = pool_values[pool][pos]
            bw = pool_base[pool][pos] * wf[..., None]
            v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
            order2 = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, order2, axis=1)
            cw = np.cumsum(np.take_along_axis(bw, order2, axis=1), axis=1)
            total = cw[:, -1:]
            tri = np.zeros((len(pos), 3), dtype=np.float64)
            for a, q in enumerate((0.1, 0.5, 0.9)):
                hit = cw >= q * total
                pp = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
                tri[:, a] = np.take_along_axis(vs, pp[:, None], axis=1)[:, 0]
            tri.sort(axis=1)
            s_top = s[:, 0]
            mean_dl = (wf * dl).sum(1) / np.maximum(wf.sum(1), 1e-12)
            mean_w = wf.mean(1)
            for a, q in enumerate(quer):
                key = (int(have[q]), m)
                r = row_of_pair[key]
                knn_triples[r] = tri[a]
                knn_feats[r] = [tri[a, 0], tri[a, 1], tri[a, 2], s_top[a], mean_dl[a], mean_w[a]]
        print(f"knn model {models[m]} done", flush=True)

    y_list = []
    w_list = []
    row_list = []
    for i, r in enumerate(rows):
        ys = np.log1p(np.asarray(r["outputs"], dtype=np.float64))
        y_list.append(ys)
        w_list.append(np.full(len(ys), 1.0 / len(ys)))
        row_list.append(np.full(len(ys), i, dtype=np.int64))
    y_flat = np.concatenate(y_list)
    w_flat = np.concatenate(w_list)
    row_flat = np.concatenate(row_list)

    emb_rows = np.asarray([emb[pidx[r["prompt_id"]]] for r in rows], dtype=np.float32)
    np.savez_compressed(
        CACHE / "features.npz",
        base=base, onehot=onehot, probas=probas.astype(np.float32),
        emb=emb_rows, knn_feats=knn_feats.astype(np.float32),
        knn_triples=knn_triples, folds=folds, true_s=true_s,
        y_flat=y_flat, w_flat=w_flat, row_flat=row_flat)
    (CACHE / "meta.json").write_text(json.dumps({
        "base_names": base_names, "sources": sources, "models": models,
        "rows": len(rows), "prompts": len(prompts_sorted)}, ensure_ascii=False, indent=2))
    print("saved", CACHE / "features.npz", flush=True)


def load() -> dict:
    path = CACHE / "features.npz"
    if not path.exists():
        build()
    data = dict(np.load(path))
    meta = json.loads((CACHE / "meta.json").read_text())
    return {"data": data, "meta": meta, "rows": load_rows()}


if __name__ == "__main__":
    build()
