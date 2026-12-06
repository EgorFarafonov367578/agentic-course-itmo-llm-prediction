"""e3-hetero-blend: 0.5 x (dense-embedding PCA + TF-IDF SVD + kNN LGB)
+ 0.5 x (rich 26-descriptor kNN LGB), intervals by source x tercile lambda.

The two branches share the frozen prompt embeddings and the pair table but use
different source classifiers and different LightGBM feature views: e2-dense-text-lgb
sees dense PCA/text SVD coordinates plus six kernel kNN summaries; e1-richknn-lgb
sees the 26-descriptor weighted neighbour response distribution. Their errors are
decorrelated (different features, different calibration), so the equal-weight blend
of the three quantile triples beats either branch and the c1 control on honest
family-CV. Row prediction depends only on the row and the frozen train artifacts.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

HERE = Path(__file__).resolve().parent
P1 = json.loads((HERE / "params_e1.json").read_text())
P2 = json.loads((HERE / "params_e2.json").read_text())
PB = json.loads((HERE / "params.json").read_text())
MODELS = list(P1["models"])
MODEL_IX = {m: i for i, m in enumerate(MODELS)}
CLASSES = P1["classes"]
LAM_LO = np.asarray(PB["lam_lo_table"], dtype=np.float64)
LAM_HI = np.asarray(PB["lam_hi_table"], dtype=np.float64)
EDGES = np.asarray(PB["bucket_edges"], dtype=np.float64)
W2 = float(PB["w_e2"])
W1 = float(PB["w_e1"])

EMB = np.load(HERE / "emb.npy").astype(np.float32)
PAIRS = np.load(HERE / "pairs.npz")
PIDX, MIDX = PAIRS["pidx"].astype(np.int64), PAIRS["midx"].astype(np.int64)
OFFSETS, VALUES = PAIRS["offsets"], PAIRS["values"]
PTOK = np.log1p(PAIRS["ptok"].astype(np.float64))
PSRC = PAIRS["psrc"].astype(np.int64)
MAX_ANS = 30
TAU_S = float(P1["kernel_tau"])
TAU_LEN = float(P1["tau_len"])
SRC_EXP = float(P1["src_exp"])
K = int(P1["k"])
Q1 = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
TH1 = (3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)

def vocab_index(raw):
    # Control-format vocabularies are lists (index = position); e2 ships a term ->
    # index dict. Map both to the column order used by idf.npy.
    return ({term: i for i, term in enumerate(raw)} if isinstance(raw, list)
            else {term: int(i) for term, i in raw.items()})


def text_pack(prefix):
    return (vocab_index(json.loads((HERE / f"vocab_{prefix}.json").read_text())),
            np.load(HERE / f"idf_{prefix}.npy"),
            np.load(HERE / f"coef_{prefix}.npy"),
            np.load(HERE / f"intercept_{prefix}.npy"))


TEXT1 = text_pack("e1")
TEXT2 = text_pack("e2")
PCA_COMPONENTS = np.load(HERE / "pca_components.npy").astype(np.float32)
SVD_COMPONENTS = np.load(HERE / "svd_components.npy").astype(np.float32)
B1 = {n: lgb.Booster(model_file=str(HERE / f"model_e1_{n}.txt")) for n in ("lo", "pred", "hi")}
B2 = {n: lgb.Booster(model_file=str(HERE / f"model_e2_{n}.txt")) for n in ("lo", "pred", "hi")}


class PerModel:
    def __init__(self, model_ix: int) -> None:
        take = np.flatnonzero(MIDX == model_ix)
        self.pool = PIDX[take]
        self.emb = np.ascontiguousarray(EMB[self.pool])
        self.logtok = PTOK[take]
        self.src = PSRC[take]
        n = len(self.pool)
        self.values = np.zeros((n, MAX_ANS), dtype=np.float64)
        self.base = np.zeros((n, MAX_ANS), dtype=np.float64)
        for i, slot in enumerate(take):
            a, b = OFFSETS[slot], OFFSETS[slot + 1]
            ys = np.log1p(VALUES[a:b].astype(np.float64))
            self.values[i, :len(ys)] = ys
            self.base[i, :len(ys)] = 1.0 / len(ys)


INDEX: dict[int, PerModel] = {}


def neighbours(pm: PerModel, qe: np.ndarray, qtok: np.ndarray):
    sims = qe @ pm.emb.T
    kk = min(K, len(pm.pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rowsort = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rowsort, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)[:, :K]
    s = np.clip(np.take_along_axis(rowsort, order, axis=1)[:, :K].astype(np.float64), 0.0, None)
    w = np.exp((s - s[:, :1]) / TAU_S)
    dl = np.abs(pm.logtok[pos] - qtok[:, None])
    return pos, s, w, w * np.exp(-dl / TAU_LEN), dl


def branch_rich(pm, pos, s, dl, wf, q_prob):
    match = np.take_along_axis(q_prob, pm.src[pos], axis=1)
    wf = wf * match ** SRC_EXP
    v = pm.values[pos]
    bw = pm.base[pos] * wf[..., None]
    v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
    order2 = np.argsort(v, axis=1, kind="stable")
    vs = np.take_along_axis(v, order2, axis=1)
    bws = np.take_along_axis(bw, order2, axis=1)
    cw = np.cumsum(bws, axis=1)
    total = cw[:, -1:]
    mean = (vs * bws).sum(1) / total[:, 0]
    var = (((vs - mean[:, None]) ** 2) * bws).sum(1) / total[:, 0]
    sd = np.sqrt(np.maximum(var, 1e-9))
    skew = (((vs - mean[:, None]) ** 3) * bws).sum(1) / total[:, 0] / sd ** 3
    kurt = (((vs - mean[:, None]) ** 4) * bws).sum(1) / total[:, 0] / sd ** 4
    qv = np.zeros((len(pos), len(Q1)))
    for a, q in enumerate(Q1):
        hit = cw >= q * total
        pp = np.where(hit.any(1), hit.argmax(1), vs.shape[1] - 1)
        qv[:, a] = np.take_along_axis(vs, pp[:, None], axis=1)[:, 0]
    frac = np.stack([(vs <= t).astype(float).mean(1) for t in TH1], 1)
    extra = np.stack([s[:, 0], s.mean(1), s.std(1), wf.mean(1), dl.mean(1),
                      match.mean(1), match.max(1), wf.sum(1)], 1)
    return np.concatenate([mean[:, None], sd[:, None], skew[:, None], kurt[:, None],
                           qv, frac, extra], 1)


def branch_knn6(pm, pos, s, dl, wf, q_prob):
    match = np.take_along_axis(q_prob, pm.src[pos], axis=1)
    wf = wf * match ** SRC_EXP
    v = pm.values[pos]
    bw = pm.base[pos] * wf[..., None]
    v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
    order2 = np.argsort(v, axis=1, kind="stable")
    vs = np.take_along_axis(v, order2, axis=1)
    cw = np.cumsum(np.take_along_axis(bw, order2, axis=1), axis=1)
    total = cw[:, -1:]
    out = []
    for q in (0.1, 0.5, 0.9):
        hit = cw >= q * total
        p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
        out.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
    return np.stack([np.clip(out[0], 0.0, None), out[1], out[2],
                     s[:, 0], dl.mean(axis=1), wf.mean(axis=1)], axis=1)


def main() -> None:
    task = json.loads(sys.stdin.read())
    rows = json.loads(task["input"])["rows"]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    models_dir = os.environ.get("ARENA_MODELS_DIR", "/opt/models")
    parts = []
    for name in P1["emb_models"]:
        st = SentenceTransformer(os.path.join(models_dir, name), device="cpu")
        st.max_seq_length = int(P1["emb_max_seq"][name])
        prefix = P1["emb_prefixes"].get(name, "")
        part = st.encode([prefix + r["prompt"] for r in rows], batch_size=64,
                         convert_to_numpy=True, show_progress_bar=False,
                         normalize_embeddings=True)
        part = np.asarray(part, dtype=np.float32)
        part /= np.linalg.norm(part, axis=1, keepdims=True) + 1e-12
        parts.append(part)
        del st
    emb_q = np.concatenate(parts, axis=1) / np.sqrt(float(len(parts)))
    emb_q /= np.linalg.norm(emb_q, axis=1, keepdims=True) + 1e-12

    prompts = [r["prompt"] for r in rows]
    text1 = runtime.sparse_rows(runtime.batch_tfidf(prompts, TEXT1[0], TEXT1[1]),
                                len(rows), len(TEXT1[0]))
    text2 = runtime.sparse_rows(runtime.batch_tfidf(prompts, TEXT2[0], TEXT2[1]),
                                len(rows), len(TEXT2[0]))
    prob1 = runtime.source_probas(text1, TEXT1[2], TEXT1[3])
    prob2 = runtime.source_probas(text2, TEXT2[2], TEXT2[3])

    g = P1["global_quantiles_tokens"]
    g_lo, g_pred, g_hi = (float(np.log1p(v)) for v in g)
    rich = np.zeros((len(rows), 26), dtype=np.float64)
    rich[:, 0] = (g_lo + g_pred + g_hi) / 3.0
    rich[:, 1] = (g_hi - g_lo) / 4.0
    rich[:, 4:11] = (g_lo, g_lo, (g_lo + g_pred) / 2, g_pred,
                     (g_pred + g_hi) / 2, g_hi, g_hi)
    rich[:, 11:18] = 0.5
    knn6 = np.zeros((len(rows), 6), dtype=np.float64)
    knn6[:, :] = (g_lo, g_pred, g_hi, 0.0, 4.0, 0.0)
    groups: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        mi = MODEL_IX.get(row["model"])
        if mi is not None:
            groups.setdefault(mi, []).append(i)
    for mi, idxs in groups.items():
        if mi not in INDEX:
            INDEX[mi] = PerModel(mi)
        pm = INDEX[mi]
        tok = np.log1p(np.array([float(rows[i]["input_tokens"]) for i in idxs], dtype=np.float64))
        pos, s, _w, wf, dl = neighbours(pm, emb_q[idxs], tok)
        rich[idxs] = branch_rich(pm, pos, s, dl, wf, prob1[idxs])
        knn6[idxs] = branch_knn6(pm, pos, s, dl, wf, prob2[idxs])

    feats = []
    for r in rows:
        f = runtime.row_features(r["prompt"], r["model"], r["input_tokens"])
        f.pop("model", None)
        feats.append(f)
    n_base1 = len(P1["feature_names"]) - len(MODELS) - len(CLASSES) - 26
    names1 = P1["feature_names"][:n_base1]
    base1 = np.asarray([[f[k] for k in names1] for f in feats], dtype=np.float32)
    onehot = np.asarray([[1.0 if r["model"] == m else 0.0 for m in MODELS] for r in rows],
                        dtype=np.float32)
    x1 = np.concatenate([base1, onehot, prob1, rich], axis=1).astype(np.float32)
    assert x1.shape[1] == len(P1["feature_names"]), (x1.shape, len(P1["feature_names"]))

    z_emb = (emb_q @ PCA_COMPONENTS.T).astype(np.float32)
    z_svd = runtime.svd_project(text2, SVD_COMPONENTS).astype(np.float32)
    n_base2 = len(P2["feature_names"]) - len(MODELS) - len(CLASSES) - 6 \
        - z_emb.shape[1] - z_svd.shape[1]
    names2 = P2["feature_names"][:n_base2]
    base2 = np.asarray([[f[k] for k in names2] for f in feats], dtype=np.float32)
    x2 = np.concatenate([base2, onehot, prob2, knn6, z_emb, z_svd], axis=1).astype(np.float32)
    assert x2.shape[1] == len(P2["feature_names"]), (x2.shape, len(P2["feature_names"]))

    t1 = np.column_stack([B1[n].predict(x1) for n in ("lo", "pred", "hi")])
    t1.sort(axis=1)
    t2 = np.column_stack([B2[n].predict(x2) for n in ("lo", "pred", "hi")])
    t2.sort(axis=1)
    tri = W1 * t1 + W2 * t2
    tri.sort(axis=1)
    bucket = np.searchsorted(EDGES, tri[:, 1], side="right")
    pick = np.arange(len(rows))
    lam_lo = (prob1 @ LAM_LO)[pick, bucket]
    lam_hi = (prob1 @ LAM_HI)[pick, bucket]
    tri[:, 0] = tri[:, 1] - lam_lo * (tri[:, 1] - tri[:, 0])
    tri[:, 2] = tri[:, 1] + lam_hi * (tri[:, 2] - tri[:, 1])

    answer: dict[str, dict[str, int]] = {}
    for i, row in enumerate(rows):
        lo, pred, hi = (int(round(float(np.expm1(t)))) for t in tri[i])
        lo, pred, hi = min(lo, pred), pred, max(hi, pred)
        answer[row["id"]] = {"pred": max(pred, 0), "lo": max(lo, 0), "hi": max(hi, 0)}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
