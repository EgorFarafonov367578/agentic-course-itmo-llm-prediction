"""Reproduce every artifact of e1-richknn-lgb from the frozen train split.

The pipeline mirrors the control d5-srckernel-lgb for the parts it inherits (the two
frozen prompt embeddings, the pair table with true sources, the TF-IDF source
classifier) and replaces the six control kNN features with 26 descriptors of the
source/length-kernel weighted neighbour response distribution. Quantile LightGBM is
trained on row features + model one-hot + source probabilities + rich kNN features;
interval width is calibrated by honest family-CV source x predicted-tercile lambda
tables.

Usage (from the repository root, with the harness venv that has numpy/lightgbm/
sentence-transformers):

    ARENA_MODELS_DIR=~/arena-ar09-c1-analysis/models \
        cases/ar09/harness/.venv/bin/python cases/ar09/ways/e1-richknn-lgb/fit.py

``--limit N`` keeps the first N train rows and is only meant as a fast smoke run:
the fold split, lambda tables and CV numbers are not meaningful on it.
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_TRAIN = ROOT / "cases/ar09/dataset/data/castillo.train.jsonl"
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

K, KERNEL_TAU, TAU_LEN, SRC_EXP, MAX_ANS = 50, 0.10, 0.5, 0.4, 30
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
THRESHOLDS = (3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)
RICH_NAMES = (["knn_mean", "knn_sd", "knn_skew", "knn_kurt"]
              + [f"knn_q{int(q * 100)}" for q in QUANTILES]
              + [f"knn_frac_le_{t}" for t in THRESHOLDS]
              + ["knn_top1", "knn_sim_mean", "knn_sim_std", "knn_w_mean",
                 "knn_dlog_mean", "knn_match_mean", "knn_match_max", "knn_w_sum"])
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3,
                         max_features=300000, lowercase=True, strip_accents="unicode")
LGB_PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, verbose=-1, seed=17)
GRID = np.round(np.arange(0.6, 2.01, 0.05), 3)
MIN_CELL = 300
EMB_MODELS = ["bge-small-en-v1.5", "multilingual-e5-small"]
EMB_MAX_SEQ = {m: 256 for m in EMB_MODELS}
EMB_PREFIXES = {m: "query: " if m.startswith("multilingual") else "" for m in EMB_MODELS}


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def load_rows(path: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append({
                "id": rec["id"], "prompt": rec["input"]["prompt"],
                "prompt_id": rec["meta"]["prompt_id"], "model": rec["input"]["model"],
                "input_tokens": int(rec["input"]["input_tokens"]),
                "outputs": [int(v) for v in rec["reference"]["output_tokens"]],
                "source": rec["meta"]["source"], "family": rec["meta"]["family"],
                "fold": fold_of_family(rec["meta"]["family"]),
            })
            if limit is not None and len(rows) >= limit:
                break
    return rows


def score_triples(oof: np.ndarray, rows: list[dict]) -> dict:
    loss = mae = cov = width = 0.0
    for i, r in enumerate(rows):
        ys = np.log1p(np.asarray(r["outputs"], dtype=np.float64))
        lo, p, hi = oof[i]
        u_lo, u_hi = ys - lo, ys - hi
        loss += float(np.mean(np.abs(ys - p)
                              + 2 * np.maximum(0.1 * u_lo, -0.9 * u_lo)
                              + 2 * np.maximum(0.9 * u_hi, -0.1 * u_hi)))
        mae += float(np.mean(np.abs(ys - p)))
        cov += float(np.mean((ys >= lo) & (ys <= hi)))
        width += hi - lo
    n = len(rows)
    return {"score": loss / n, "mae": mae / n, "coverage": cov / n,
            "width": width / n, "rows": n}


def embed_prompts(texts: list[str], models_dir: str) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(0)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    parts = []
    for name in EMB_MODELS:
        st = SentenceTransformer(os.path.join(models_dir, name), device="cpu")
        st.max_seq_length = EMB_MAX_SEQ[name]
        part = st.encode([EMB_PREFIXES[name] + t for t in texts], batch_size=64,
                         convert_to_numpy=True, show_progress_bar=False,
                         normalize_embeddings=True)
        part = np.asarray(part, dtype=np.float32)
        part /= np.linalg.norm(part, axis=1, keepdims=True) + 1e-12
        parts.append(part)
        del st
    emb = np.concatenate(parts, axis=1) / np.sqrt(float(len(parts)))
    return (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)).astype(np.float16)


def rich_block(pv, pb, pl, ps, em, quer, pool, q_tok, q_prob):
    """26 weighted-distribution descriptors for each query row against its pool."""
    sims = em[quer] @ em[pool].T
    kk = min(K, len(pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rs = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rs, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)[:, :K]
    s = np.clip(np.take_along_axis(rs, order, axis=1)[:, :K].astype(np.float64), 0.0, None)
    w = np.exp((s - s[:, :1]) / KERNEL_TAU)
    dl = np.abs(pl[pool][pos] - q_tok[:, None])
    wf = w * np.exp(-dl / TAU_LEN)
    match = np.take_along_axis(q_prob, ps[pool][pos], axis=1)
    wf = wf * match ** SRC_EXP
    v = pv[pool][pos]
    bw = pb[pool][pos] * wf[..., None]
    v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
    o2 = np.argsort(v, axis=1, kind="stable")
    vs = np.take_along_axis(v, o2, axis=1)
    bws = np.take_along_axis(bw, o2, axis=1)
    cw = np.cumsum(bws, axis=1)
    total = cw[:, -1:]
    mean = (vs * bws).sum(1) / total[:, 0]
    var = (((vs - mean[:, None]) ** 2) * bws).sum(1) / total[:, 0]
    sd = np.sqrt(np.maximum(var, 1e-9))
    skew = (((vs - mean[:, None]) ** 3) * bws).sum(1) / total[:, 0] / sd ** 3
    kurt = (((vs - mean[:, None]) ** 4) * bws).sum(1) / total[:, 0] / sd ** 4
    qv = np.zeros((len(pos), len(QUANTILES)))
    for a, q in enumerate(QUANTILES):
        hit = cw >= q * total
        pp = np.where(hit.any(1), hit.argmax(1), vs.shape[1] - 1)
        qv[:, a] = np.take_along_axis(vs, pp[:, None], axis=1)[:, 0]
    frac = np.stack([(vs <= t).astype(float).mean(1) for t in THRESHOLDS], 1)
    extra = np.stack([s[:, 0], s.mean(1), s.std(1), wf.mean(1), dl.mean(1),
                      match.mean(1), match.max(1), wf.sum(1)], 1)
    return np.concatenate([mean[:, None], sd[:, None], skew[:, None], kurt[:, None],
                           qv, frac, extra], 1)


def fit_side(oof, g, side, y_flat, w_flat, row_flat):
    boundary_col, q, q2 = (0, 0.1, 0.9) if side == "lo" else (2, 0.9, 0.1)
    pred, boundary = oof[g, 1], oof[g, boundary_col]
    mask = np.isin(row_flat, g)
    local = np.searchsorted(g, row_flat[mask])
    y, w = y_flat[mask], w_flat[mask]
    best, best_val = None, None
    for cand in GRID:
        v = (pred + cand * (boundary - pred) if side == "hi"
             else pred - cand * (pred - boundary))
        u = y - v[local]
        val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
        if best_val is None or val < best_val:
            best, best_val = float(cand), val
    return best


def calibrate_honest(oof, folds, probas, true_s, n_sources, edges_of):
    cal = oof.copy()
    per_fold = {}
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        edges = edges_of(oof[tr, 1])
        bucket = np.searchsorted(edges, oof[:, 1], side="right")
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((n_sources, 3), np.nan)
            for s in range(n_sources):
                for b in range(3):
                    g = tr[(true_s[tr] == s) & (bucket[tr] == b)]
                    if len(g) >= MIN_CELL:
                        tab[s, b] = fit_side(oof, g, side, Y_FLAT, W_FLAT, ROW_FLAT)
            for s in range(n_sources):
                ok = ~np.isnan(tab[s])
                if ok.any() and not ok.all():
                    tab[s] = np.where(ok, tab[s], np.mean(tab[s][ok]))
            nans = np.isnan(tab[:, 0])
            if nans.any():
                tab[nans] = np.nanmean(tab, axis=0)
            tabs[side] = tab
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket[te]]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket[te]]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
        fm = score_triples(cal[te], [ROWS[i] for i in te])
        per_fold[fold] = {k: (round(float(v), 5) if isinstance(v, float) else v)
                          for k, v in fm.items()}
    return cal, per_fold


Y_FLAT = W_FLAT = ROW_FLAT = None
ROWS: list[dict] = []


def main() -> None:
    global Y_FLAT, W_FLAT, ROW_FLAT, ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    ROWS = load_rows(args.train, args.limit)
    rows = ROWS
    folds = np.array([r["fold"] for r in rows], dtype=np.int64)
    sources = sorted({r["source"] for r in rows})
    models = sorted({r["model"] for r in rows})
    model_ix = {m: i for i, m in enumerate(models)}
    prompts_sorted = sorted({r["prompt_id"] for r in rows})
    pidx = {p: i for i, p in enumerate(prompts_sorted)}
    texts = {}
    for r in rows:
        texts.setdefault(r["prompt_id"], r["prompt"])
    print(f"{len(rows)} rows, {len(prompts_sorted)} prompts, {len(models)} models", flush=True)

    models_dir = os.environ.get("ARENA_MODELS_DIR", "/opt/models")
    emb = embed_prompts([texts[p] for p in prompts_sorted], models_dir)
    print(f"embeddings {emb.shape} ({time.time() - t0:.0f}s)", flush=True)

    pairs = [(pidx[r["prompt_id"]], model_ix[r["model"]], r["outputs"],
              float(r["input_tokens"]), sources.index(r["source"])) for r in rows]
    offsets = np.zeros(len(pairs) + 1, dtype=np.int64)
    values = np.concatenate([np.asarray(p[2], dtype=np.int64) for p in pairs])
    for j, p in enumerate(pairs):
        offsets[j + 1] = offsets[j] + len(p[2])
    np.savez_compressed(args.out / "pairs.npz",
                        pidx=np.array([p[0] for p in pairs], dtype=np.int64),
                        midx=np.array([p[1] for p in pairs], dtype=np.int64),
                        offsets=offsets, values=values,
                        ptok=np.array([p[3] for p in pairs], dtype=np.float64),
                        psrc=np.array([p[4] for p in pairs], dtype=np.int64))
    np.save(args.out / "emb.npy", emb)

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

    vec = TfidfVectorizer(**VECTORIZER_KWARGS)
    tf_all = vec.fit_transform([r["prompt"] for r in rows])
    vocab = {term: int(ix) for term, ix in vec.vocabulary_.items()}
    idf = vec.idf_.astype(np.float64)
    (args.out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    np.save(args.out / "idf.npy", idf)
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(tf_all, [r["source"] for r in rows])
    assert list(clf.classes_) == sources
    np.save(args.out / "coef.npy", clf.coef_.astype(np.float32))
    np.save(args.out / "intercept.npy", clf.intercept_.astype(np.float32))
    print(f"tfidf {tf_all.shape}, source LR ({time.time() - t0:.0f}s)", flush=True)

    probas = np.zeros((len(rows), len(sources)), dtype=np.float64)
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        if not len(te) or not len(tr):
            continue
        vec_f = TfidfVectorizer(**VECTORIZER_KWARGS)
        x = vec_f.fit_transform([rows[i]["prompt"] for i in tr])
        clf_f = LogisticRegression(C=10.0, max_iter=2000)
        clf_f.fit(x, [rows[i]["source"] for i in tr])
        assert list(clf_f.classes_) == sources
        probas[te] = clf_f.predict_proba(vec_f.transform([rows[i]["prompt"] for i in te]))
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)

    pair_vals, pair_tok, pair_src = {}, {}, {}
    for j, (p, m, ys, tok, src) in enumerate(pairs):
        pair_vals[(p, m)] = np.sort(np.log1p(np.asarray(ys, dtype=np.float64)))
        pair_tok[(p, m)] = float(np.log1p(tok))
        pair_src[(p, m)] = src
    prompt_fold = np.zeros(len(prompts_sorted), dtype=np.int64)
    row_proba, row_of_pair = {}, {}
    for i, r in enumerate(rows):
        key = (pidx[r["prompt_id"]], model_ix[r["model"]])
        prompt_fold[key[0]] = r["fold"]
        row_proba.setdefault(key, probas[i])
        row_of_pair[key] = i
    rich = np.zeros((len(rows), len(RICH_NAMES)), dtype=np.float64)
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair_vals if mm == m), dtype=np.int64)
        pv = np.zeros((len(have), MAX_ANS))
        pb = np.zeros_like(pv)
        pl = np.zeros(len(have))
        ps = np.zeros(len(have), dtype=np.int64)
        for i, p in enumerate(have):
            ys = pair_vals[(int(p), m)]
            pv[i, :len(ys)] = ys
            pb[i, :len(ys)] = 1.0 / len(ys)
            pl[i] = pair_tok[(int(p), m)]
            ps[i] = pair_src[(int(p), m)]
        em = np.ascontiguousarray(emb[have].astype(np.float32))
        for fold in range(5):
            pool = np.flatnonzero(prompt_fold[have] != fold)
            quer = np.flatnonzero(prompt_fold[have] == fold)
            if not len(quer) or not len(pool):
                continue
            q_tok = pl[quer]
            q_prob = np.stack([row_proba[(int(have[q]), m)] for q in quer])
            block = rich_block(pv, pb, pl, ps, em, quer, pool, q_tok, q_prob)
            for a, q in enumerate(quer):
                rich[row_of_pair[(int(have[q]), m)]] = block[a]
        print(f"rich kNN {models[m]} done ({time.time() - t0:.0f}s)", flush=True)

    y_list, w_list, row_list = [], [], []
    for i, r in enumerate(rows):
        ys = np.log1p(np.asarray(r["outputs"], dtype=np.float64))
        y_list.append(ys)
        w_list.append(np.full(len(ys), 1.0 / len(ys)))
        row_list.append(np.full(len(ys), i, dtype=np.int64))
    Y_FLAT = np.concatenate(y_list)
    W_FLAT = np.concatenate(w_list)
    ROW_FLAT = np.concatenate(row_list)
    names = (base_names + [f"model_{m}" for m in models]
             + [f"src_{s}" for s in sources] + RICH_NAMES)
    X = np.concatenate([base, onehot, probas, rich], axis=1).astype(np.float32)

    oof = np.zeros((len(rows), 3), dtype=np.float64)
    for fold in range(5):
        tr = np.where(folds[ROW_FLAT] != fold)[0]
        te_rows = np.where(folds == fold)[0]
        if not len(te_rows):
            continue
        dtrain = lgb.Dataset(X[ROW_FLAT[tr]], label=Y_FLAT[tr], weight=W_FLAT[tr],
                             feature_name=names, free_raw_data=False)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**LGB_PARAMS, "alpha": alpha, "num_threads": args.threads},
                                dtrain, num_boost_round=350)
            pred[:, a] = booster.predict(X[te_rows])
        pred.sort(axis=1)
        oof[te_rows] = pred
        print(f"lgb fold {fold} {score_triples(pred, [rows[i] for i in te_rows])} "
              f"({time.time() - t0:.0f}s)", flush=True)

    raw = score_triples(oof, rows)
    edges_of = lambda v: np.quantile(v, np.linspace(1 / 3, 2 / 3, 2))  # noqa: E731
    cal, per_fold = calibrate_honest(oof, folds, probas, true_s, len(sources), edges_of)
    cv = score_triples(cal, rows)
    print(f"raw {raw} calibrated {cv} ({time.time() - t0:.0f}s)", flush=True)

    edges = edges_of(oof[:, 1])
    bucket = np.searchsorted(edges, oof[:, 1], side="right")
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((len(sources), 3), np.nan)
        for s in range(len(sources)):
            for b in range(3):
                g = np.where((true_s == s) & (bucket == b))[0]
                if len(g) >= MIN_CELL:
                    tab[s, b] = fit_side(oof, g, side, Y_FLAT, W_FLAT, ROW_FLAT)
            ok = ~np.isnan(tab[s])
            if ok.any() and not ok.all():
                tab[s] = np.where(ok, tab[s], np.mean(tab[s][ok]))
        nans = np.isnan(tab[:, 0])
        if nans.any():
            tab[nans] = np.nanmean(tab, axis=0)
        tabs[side] = tab

    dtrain = lgb.Dataset(X[ROW_FLAT], label=Y_FLAT, weight=W_FLAT,
                         feature_name=names, free_raw_data=False)
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**LGB_PARAMS, "alpha": alpha, "num_threads": args.threads},
                            dtrain, num_boost_round=350)
        booster.save_model(str(args.out / f"model_{['lo', 'pred', 'hi'][a]}.txt"))
    print(f"final boosters saved ({time.time() - t0:.0f}s)", flush=True)

    # Weighted fallback quantiles (each answer of a row carries weight 1/k, as in
    # the metric); used only when a row names a model absent from train.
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
    params = {
        "candidate": "e1-richknn-lgb", "models": models, "classes": sources,
        "k": K, "kernel_tau": KERNEL_TAU, "tau_len": TAU_LEN, "src_exp": SRC_EXP,
        "emb_models": EMB_MODELS, "emb_max_seq": EMB_MAX_SEQ,
        "emb_prefixes": EMB_PREFIXES,
        "global_quantiles_tokens": quantiles(rows),
        "lgb_params": {**LGB_PARAMS, "rounds": 350},
        "feature_names": names, "bucket_edges": edges.tolist(),
        "lam_lo_table": tabs["lo"].tolist(), "lam_hi_table": tabs["hi"].tolist(),
        "cv": {k: float(v) for k, v in cv.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()},
        "calibration_folds": per_fold,
        "train_rows": len(rows),
    }
    (args.out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
