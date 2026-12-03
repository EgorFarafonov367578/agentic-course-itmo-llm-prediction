"""e2-dense-text-lgb: dense-embedding PCA + TF-IDF SVD + 6 kernel kNN features in
quantile LightGBM, intervals calibrated by source x predicted-tercile lambda.

Mechanism: the control d5 learns only from the six summary kNN features and the 100
TF-IDF SVD directions; the two frozen prompt embeddings are used solely to pick
neighbours. Adding their 64 leading PCA directions gives the booster a dense,
low-noise semantic coordinate system that is orthogonal to sparse TF-IDF, and the
source-kernel kNN features keep the local response signal. Row prediction depends
only on the row itself and the frozen train artifacts.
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
CLASSES = PARAMS["classes"]
MODELS = list(PARAMS["models"])
LAM_LO = np.asarray(PARAMS["lam_lo_table"], dtype=np.float64)
LAM_HI = np.asarray(PARAMS["lam_hi_table"], dtype=np.float64)
EDGES = np.asarray(PARAMS["bucket_edges"], dtype=np.float64)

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
# The packaged vocabulary may be a list of terms (control format, index = position)
# or a term -> index mapping; both must map to the same column order as idf.npy.
VOCAB_INDEX = ({term: i for i, term in enumerate(VOCAB)} if isinstance(VOCAB, list)
               else {term: int(i) for term, i in VOCAB.items()})
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")
BOOSTERS = {name: lgb.Booster(model_file=str(HERE / f"model_{name}.txt"))
            for name in ("lo", "pred", "hi")}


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


def knn_group(pm: PerModel, qe: np.ndarray, qtok: np.ndarray,
              q_prob: np.ndarray) -> np.ndarray:
    sims = qe @ pm.emb.T
    kk = min(K, len(pm.pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rowsort = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rowsort, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)[:, :K]
    s = np.clip(np.take_along_axis(rowsort, order, axis=1)[:, :K].astype(np.float64), 0.0, None)
    w = np.exp((s - s[:, :1]) / TAU_S)
    dl = np.abs(pm.logtok[pos] - qtok[:, None])
    wf = w * np.exp(-dl / TAU_LEN)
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
    knn = np.zeros((len(rows), 6), dtype=np.float64)
    knn[:, :] = (g_lo, g_pred, g_hi, 0.0, 4.0, 0.0)
    groups: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        mi = MODEL_IX.get(row["model"])
        if mi is not None:
            groups.setdefault(mi, []).append(i)
    for mi, idxs in groups.items():
        if mi not in INDEX:
            INDEX[mi] = PerModel(mi)
        knn[idxs] = knn_group(INDEX[mi], emb_q[idxs], np.log1p(np.array(
            [float(rows[i]["input_tokens"]) for i in idxs], dtype=np.float64)),
            probas[idxs])

    z_emb = (emb_q @ PCA_COMPONENTS.T).astype(np.float32)
    z_svd = runtime.svd_project(x_text, SVD_COMPONENTS).astype(np.float32)
    n_base = len(PARAMS["feature_names"]) - len(MODELS) - len(CLASSES) - 6 \
        - z_emb.shape[1] - z_svd.shape[1]
    base_names = PARAMS["feature_names"][:n_base]
    feature_rows = []
    for row in rows:
        feats = runtime.row_features(row["prompt"], row["model"], row["input_tokens"])
        feats.pop("model")
        feature_rows.append([feats[k] for k in base_names])
    base = np.asarray(feature_rows, dtype=np.float32)
    onehot = np.asarray([[1.0 if r["model"] == m else 0.0 for m in MODELS] for r in rows],
                        dtype=np.float32)
    x = np.concatenate([base, onehot, probas, knn, z_emb, z_svd], axis=1).astype(np.float32)
    assert x.shape[1] == len(PARAMS["feature_names"]), (x.shape, len(PARAMS["feature_names"]))
    tri = np.column_stack([BOOSTERS[name].predict(x) for name in ("lo", "pred", "hi")])
    tri.sort(axis=1)
    bucket = np.searchsorted(EDGES, tri[:, 1], side="right")
    pick = np.arange(len(rows))
    lam_lo = (probas @ LAM_LO)[pick, bucket]
    lam_hi = (probas @ LAM_HI)[pick, bucket]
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
