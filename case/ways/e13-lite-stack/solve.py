"""e13-lite-stack: learned per-(source, tercile) stacking of three branch triples.

Branches: e1 rich-kNN LightGBM (26 neighbour-distribution descriptors), e4
all-feature LightGBM (6 kNN + 26 rich + PCA64 + SVD100) and the control kNN triple.
The dense-text e2 branch is dropped to cut per-batch solve time while keeping the
two strongest boosted views. Weights form a
simplex per source x predicted-tercile cell, fitted by 0.5-quantile regression on
out-of-fold predictions; the blended triple is then calibrated affinely per cell
(scale and offset minimising pinball). Row prediction uses only the row and frozen
train artifacts.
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
PARAMS = json.loads((HERE / "params.json").read_text())
MODELS = list(PARAMS["models"])
CLASSES = PARAMS["classes"]
BRANCHES = list(PARAMS["branch_order"])
W_TAB = np.asarray(PARAMS["weights"], dtype=np.float64)
WEIGHT_EDGES = np.asarray(PARAMS["weight_edges"], dtype=np.float64)
EDGES = np.asarray(PARAMS["bucket_edges"], dtype=np.float64)
LAM_LO = np.asarray(PARAMS["lam_lo_table"], dtype=np.float64)
ADD_LO = np.asarray(PARAMS["add_lo_table"], dtype=np.float64)
LAM_HI = np.asarray(PARAMS["lam_hi_table"], dtype=np.float64)
ADD_HI = np.asarray(PARAMS["add_hi_table"], dtype=np.float64)

EMB = np.load(HERE / "emb.npy").astype(np.float32)
PCA_COMPONENTS = np.load(HERE / "pca_components.npy").astype(np.float32)
SVD_COMPONENTS = np.load(HERE / "svd_components.npy").astype(np.float32)
PAIRS = np.load(HERE / "pairs.npz")
PIDX, MIDX = PAIRS["pidx"].astype(np.int64), PAIRS["midx"].astype(np.int64)
OFFSETS, VALUES = PAIRS["offsets"], PAIRS["values"]
PTOK = np.log1p(PAIRS["ptok"].astype(np.float64))
PSRC = PAIRS["psrc"].astype(np.int64)
MODEL_IX = {m: i for i, m in enumerate(MODELS)}
MAX_ANS = 30
TAU_S = float(PARAMS["kernel_tau"])
TAU_LEN = float(PARAMS["tau_len"])
SRC_EXP = float(PARAMS["src_exp"])
K = int(PARAMS["k"])

VOCAB = json.loads((HERE / "vocab.json").read_text())
VOCAB_INDEX = ({term: i for i, term in enumerate(VOCAB)} if isinstance(VOCAB, list)
               else {term: int(i) for term, i in VOCAB.items()})
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")
BOOSTERS = {b: {n: lgb.Booster(model_file=str(HERE / f"model_{b}_{n}.txt"))
                for n in ("lo", "pred", "hi")}
            for b in [x for x in BRANCHES if x != "knn"]}
FEATURES = PARAMS["branch_features"]
N_PCA = int(PARAMS["n_pca"])
N_SVD = int(PARAMS["n_svd"])
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
THRESHOLDS = (3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)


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


def _weighted(pm, qe, qtok, q_prob):
    sims = qe @ pm.emb.T
    kk = min(K, len(pm.pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rowsort = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rowsort, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)[:, :K]
    s = np.clip(np.take_along_axis(rowsort, order, axis=1)[:, :K].astype(np.float64),
                0.0, None)
    w = np.exp((s - s[:, :1]) / TAU_S)
    dl = np.abs(pm.logtok[pos] - qtok[:, None])
    wf = w * np.exp(-dl / TAU_LEN)
    match = np.take_along_axis(q_prob, pm.src[pos], axis=1)
    wf = wf * match ** SRC_EXP
    v = pm.values[pos]
    bw = pm.base[pos] * wf[..., None]
    v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
    o2 = np.argsort(v, axis=1, kind="stable")
    return (np.take_along_axis(v, o2, axis=1), np.take_along_axis(bw, o2, axis=1),
            s, wf, dl, match)


def knn_group(pm, qe, qtok, q_prob) -> np.ndarray:
    vs, bws, s, wf, dl, _ = _weighted(pm, qe, qtok, q_prob)
    cw = np.cumsum(bws, axis=1)
    total = cw[:, -1:]
    out = []
    for q in (0.1, 0.5, 0.9):
        hit = cw >= q * total
        p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
        out.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
    return np.stack([np.clip(out[0], 0.0, None), out[1], out[2],
                     s[:, 0], dl.mean(axis=1), wf.mean(axis=1)], axis=1)


def rich_group(pm, qe, qtok, q_prob) -> np.ndarray:
    vs, bws, s, wf, dl, match = _weighted(pm, qe, qtok, q_prob)
    cw = np.cumsum(bws, axis=1)
    total = cw[:, -1:]
    mean = (vs * bws).sum(1) / total[:, 0]
    var = (((vs - mean[:, None]) ** 2) * bws).sum(1) / total[:, 0]
    sd = np.sqrt(np.maximum(var, 1e-9))
    skew = (((vs - mean[:, None]) ** 3) * bws).sum(1) / total[:, 0] / sd ** 3
    kurt = (((vs - mean[:, None]) ** 4) * bws).sum(1) / total[:, 0] / sd ** 4
    qv = np.zeros((len(vs), len(QUANTILES)))
    for a, q in enumerate(QUANTILES):
        hit = cw >= q * total
        p = np.where(hit.any(1), hit.argmax(1), vs.shape[1] - 1)
        qv[:, a] = np.take_along_axis(vs, p[:, None], axis=1)[:, 0]
    frac = np.stack([(vs <= t).astype(float).mean(1) for t in THRESHOLDS], 1)
    extra = np.stack([s[:, 0], s.mean(1), s.std(1), wf.mean(1), dl.mean(1),
                      match.mean(1), match.max(1), wf.sum(1)], 1)
    return np.concatenate([mean[:, None], sd[:, None], skew[:, None], kurt[:, None],
                           qv, frac, extra], 1)


def build_base(rows, names):
    out = []
    for row in rows:
        feats = runtime.row_features(row["prompt"], row["model"], row["input_tokens"])
        feats.pop("model")
        out.append([feats[k] for k in names])
    return np.asarray(out, dtype=np.float32)


def block_size(branch: str) -> int:
    size = 0
    if branch in ("e2", "e4"):
        size += 6 + N_PCA + N_SVD
    if branch in ("e1", "e4"):
        size += 26
    return size


def branch_matrix(branch, rows, z_emb, z_svd, onehot, probas, knn, rich):
    names = FEATURES[branch]
    n_base = len(names) - len(MODELS) - len(CLASSES) - block_size(branch)
    base = build_base(rows, names[:n_base])
    if branch == "e1":
        x = np.concatenate([base, onehot, probas, rich], axis=1)
    elif branch == "e2":
        x = np.concatenate([base, onehot, probas, knn, z_emb, z_svd], axis=1)
    else:
        x = np.concatenate([base, onehot, probas, knn, rich, z_emb, z_svd], axis=1)
    assert x.shape[1] == len(names), (branch, x.shape, len(names))
    return x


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
    for name in PARAMS["emb_models"]:
        st = SentenceTransformer(os.path.join(models_dir, name), device="cpu")
        st.max_seq_length = int(PARAMS["emb_max_seq"][name])
        prefix = PARAMS["emb_prefixes"].get(name, "")
        part = st.encode([prefix + r["prompt"] for r in rows], batch_size=64,
                         convert_to_numpy=True, show_progress_bar=False,
                         normalize_embeddings=True)
        part = np.asarray(part, dtype=np.float32)
        part /= np.linalg.norm(part, axis=1, keepdims=True) + 1e-12
        parts.append(part)
        del st
    emb_q = np.concatenate(parts, axis=1) / np.sqrt(float(len(parts)))
    emb_q /= np.linalg.norm(emb_q, axis=1, keepdims=True) + 1e-12

    tfidf = runtime.batch_tfidf([r["prompt"] for r in rows], VOCAB_INDEX, IDF)
    x_text = runtime.sparse_rows(tfidf, len(rows), len(VOCAB))
    probas = runtime.source_probas(x_text, COEF, INTERCEPT)

    g_lo, g_pred, g_hi = (float(np.log1p(v)) for v in PARAMS["global_quantiles_tokens"])
    knn = np.tile(np.array([g_lo, g_pred, g_hi, 0.0, 4.0, 0.0]), (len(rows), 1))
    rich = np.zeros((len(rows), 26), dtype=np.float64)
    rich[:, 0] = (g_lo + g_pred + g_hi) / 3.0
    rich[:, 1] = (g_hi - g_lo) / 4.0
    rich[:, 4:11] = (g_lo, g_lo, (g_lo + g_pred) / 2, g_pred,
                     (g_pred + g_hi) / 2, g_hi, g_hi)
    rich[:, 11:18] = 0.5
    groups: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        mi = MODEL_IX.get(row["model"])
        if mi is not None:
            groups.setdefault(mi, []).append(i)
    for mi, idxs in groups.items():
        if mi not in INDEX:
            INDEX[mi] = PerModel(mi)
        pm = INDEX[mi]
        qtok = np.log1p(np.array([float(rows[i]["input_tokens"]) for i in idxs],
                                 dtype=np.float64))
        knn[idxs] = knn_group(pm, emb_q[idxs], qtok, probas[idxs])
        rich[idxs] = rich_group(pm, emb_q[idxs], qtok, probas[idxs])

    z_emb = (emb_q @ PCA_COMPONENTS.T).astype(np.float32)
    z_svd = runtime.svd_project(x_text, SVD_COMPONENTS).astype(np.float32)
    onehot = np.asarray([[1.0 if r["model"] == m else 0.0 for m in MODELS] for r in rows],
                        dtype=np.float32)
    triples = {}
    for b in [x for x in BRANCHES if x != "knn"]:
        x = branch_matrix(b, rows, z_emb, z_svd, onehot, probas, knn, rich)
        tri = np.column_stack([BOOSTERS[b][n].predict(x) for n in ("lo", "pred", "hi")])
        tri.sort(axis=1)
        triples[b] = tri
    triples["knn"] = knn[:, :3].copy()

    stack = np.stack([triples[b] for b in BRANCHES], axis=1)
    wb = np.searchsorted(WEIGHT_EDGES, stack[:, :, 1].mean(1), side="right")
    w_row = np.einsum("ns,sbj->nbj", probas, W_TAB)[np.arange(len(rows)), wb]
    blend = np.sum(w_row[:, :, None] * stack, axis=1)
    bucket = np.searchsorted(EDGES, blend[:, 1], side="right")
    pick = np.arange(len(rows))
    lam_lo = (probas @ LAM_LO)[pick, bucket]
    lam_hi = (probas @ LAM_HI)[pick, bucket]
    add_lo = (probas @ ADD_LO)[pick, bucket]
    add_hi = (probas @ ADD_HI)[pick, bucket]
    blend[:, 0] = blend[:, 1] - lam_lo * (blend[:, 1] - blend[:, 0]) - add_lo
    blend[:, 2] = blend[:, 1] + lam_hi * (blend[:, 2] - blend[:, 1]) + add_hi
    blend[:, 0] = np.minimum(blend[:, 0], blend[:, 1])
    blend[:, 2] = np.maximum(blend[:, 2], blend[:, 1])

    answer: dict[str, dict[str, int]] = {}
    for i, row in enumerate(rows):
        lo, pred, hi = (int(round(float(np.expm1(t)))) for t in blend[i])
        lo, pred, hi = min(lo, pred), pred, max(hi, pred)
        answer[row["id"]] = {"pred": max(pred, 0), "lo": max(lo, 0), "hi": max(hi, 0)}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
