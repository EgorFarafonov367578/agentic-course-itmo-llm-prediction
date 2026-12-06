"""e4-allfeat-lgb: one quantile LightGBM over every feature view of the campaign —
dense-embedding PCA, TF-IDF SVD, the six kernel kNN summaries and the 26-descriptor
neighbour distribution — with source x tercile affine calibration (scale + offset).

Mechanism: e1 and e2 give the booster two disjoint views of the neighbourhood; a
single model can allocate splits across both views instead of averaging two
independently calibrated triples, which should lower the leaf-level noise that the
blend leaves in place. Row prediction depends only on the row and frozen artifacts.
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
ADD_LO = np.asarray(PARAMS["add_lo_table"], dtype=np.float64)
ADD_HI = np.asarray(PARAMS["add_hi_table"], dtype=np.float64)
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
VOCAB_INDEX = ({term: i for i, term in enumerate(VOCAB)} if isinstance(VOCAB, list)
               else {term: int(i) for term, i in VOCAB.items()})
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")
BOOSTERS = {name: lgb.Booster(model_file=str(HERE / f"model_{name}.txt"))
            for name in ("lo", "pred", "hi")}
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


def all_group(pm: PerModel, qe: np.ndarray, qtok: np.ndarray, q_prob: np.ndarray) -> np.ndarray:
    """32 features: six kernel kNN summaries followed by the 26 rich descriptors."""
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
    bws = np.take_along_axis(bw, order2, axis=1)
    cw = np.cumsum(bws, axis=1)
    total = cw[:, -1:]
    tri = np.zeros((len(pos), 3))
    for a, q in enumerate((0.1, 0.5, 0.9)):
        hit = cw >= q * total
        pp = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
        tri[:, a] = np.take_along_axis(vs, pp[:, None], axis=1)[:, 0]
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
    rich = np.concatenate([mean[:, None], sd[:, None], skew[:, None], kurt[:, None],
                           qv, frac, extra], 1)
    knn6 = np.stack([np.clip(tri[:, 0], 0.0, None), tri[:, 1], tri[:, 2],
                     s[:, 0], dl.mean(1), wf.mean(1)], 1)
    return np.concatenate([knn6, rich], 1)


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
    # Fallback for a model absent from train: global quantiles in place of the kNN
    # summaries (columns 0-5) and a flat neighbour distribution (columns 6-31).
    feats = np.zeros((len(rows), 32), dtype=np.float64)
    feats[:, 0:6] = (g_lo, g_pred, g_hi, 0.0, 4.0, 0.0)
    feats[:, 6] = (g_lo + g_pred + g_hi) / 3.0
    feats[:, 7] = (g_hi - g_lo) / 4.0
    feats[:, 10:17] = (g_lo, g_lo, (g_lo + g_pred) / 2, g_pred,
                       (g_pred + g_hi) / 2, g_hi, g_hi)
    feats[:, 17:24] = 0.5
    groups: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        mi = MODEL_IX.get(row["model"])
        if mi is not None:
            groups.setdefault(mi, []).append(i)
    for mi, idxs in groups.items():
        if mi not in INDEX:
            INDEX[mi] = PerModel(mi)
        feats[idxs] = all_group(INDEX[mi], emb_q[idxs], np.log1p(np.array(
            [float(rows[i]["input_tokens"]) for i in idxs], dtype=np.float64)),
            probas[idxs])

    z_emb = (emb_q @ PCA_COMPONENTS.T).astype(np.float32)
    z_svd = runtime.svd_project(x_text, SVD_COMPONENTS).astype(np.float32)
    n_base = len(PARAMS["feature_names"]) - len(MODELS) - len(CLASSES) - 32 \
        - z_emb.shape[1] - z_svd.shape[1]
    base_names = PARAMS["feature_names"][:n_base]
    feature_rows = []
    for row in rows:
        rf = runtime.row_features(row["prompt"], row["model"], row["input_tokens"])
        rf.pop("model", None)
        feature_rows.append([rf[k] for k in base_names])
    base = np.asarray(feature_rows, dtype=np.float32)
    onehot = np.asarray([[1.0 if r["model"] == m else 0.0 for m in MODELS] for r in rows],
                        dtype=np.float32)
    x = np.concatenate([base, onehot, probas, feats, z_emb, z_svd], axis=1).astype(np.float32)
    assert x.shape[1] == len(PARAMS["feature_names"]), (x.shape, len(PARAMS["feature_names"]))
    tri = np.column_stack([BOOSTERS[name].predict(x) for name in ("lo", "pred", "hi")])
    tri.sort(axis=1)
    bucket = np.searchsorted(EDGES, tri[:, 1], side="right")
    pick = np.arange(len(rows))
    lam_lo = (probas @ LAM_LO)[pick, bucket]
    lam_hi = (probas @ LAM_HI)[pick, bucket]
    add_lo = (probas @ ADD_LO)[pick, bucket]
    add_hi = (probas @ ADD_HI)[pick, bucket]
    tri[:, 0] = tri[:, 1] - lam_lo * (tri[:, 1] - tri[:, 0]) - add_lo
    tri[:, 2] = tri[:, 1] + lam_hi * (tri[:, 2] - tri[:, 1]) + add_hi
    tri[:, 0] = np.minimum(tri[:, 0], tri[:, 1])
    tri[:, 2] = np.maximum(tri[:, 2], tri[:, 1])

    answer: dict[str, dict[str, int]] = {}
    for i, row in enumerate(rows):
        lo, pred, hi = (int(round(float(np.expm1(t)))) for t in tri[i])
        lo, pred, hi = min(lo, pred), pred, max(hi, pred)
        answer[row["id"]] = {"pred": max(pred, 0), "lo": max(lo, 0), "hi": max(hi, 0)}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
