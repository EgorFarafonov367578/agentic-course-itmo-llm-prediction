"""d1-knn-lambda: kNN-ансамбль c4 (MiniLM+bge+e5 @256 + ядро длины) + пер-источниковая
λ-калибровка интервалов (источник × терциль предсказанной медианы).

Протокол немодельного runner: stdin {"input": "<JSON батча>", ...}, stdout
{"answer": "<JSON {id: {pred, lo, hi}}>"} в токенах. Предсказание строки зависит
только от её собственного входа.

Механизм: базовые тройки — как у c4-knn-ens3len (взвешенные квантили 0.1/0.5/0.9
объединения ответов k=50 соседей той же модели; вес пары = exp((s−s_max)/0.10) ×
exp(−|Δ log1p(input_tokens)|/0.5)). Поверх — λ(x) = Σ_s p_s(x)·λ[s, b(x)]: вероятности
источника p_s — softmax TF-IDF+LR (vocab/idf/coef/intercept из train, чистый numpy),
b(x) — терциль предсказанной медианы; lo' = pred − λ_lo(pred − lo),
hi' = pred + λ_hi(hi − pred) в log1p. Мотивация (находки B и D): условная ширина
распределения ответов различается по источникам (кодовые ~1.1–1.4, чатовые ~1.7–2.0)
и по длине ответа; честный family-CV 0.94381 против 0.95273 у c4.
"""
import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "params.json").read_text())
EMB = np.load(HERE / "emb.npy").astype(np.float32)  # (P, 3*dim), нормированные
PAIRS = np.load(HERE / "pairs.npz")
PIDX, MIDX = PAIRS["pidx"].astype(np.int64), PAIRS["midx"].astype(np.int64)
OFFSETS, VALUES = PAIRS["offsets"], PAIRS["values"]
PTOK = np.log1p(PAIRS["ptok"].astype(np.float64))
MODEL_IX = {m: i for i, m in enumerate(PARAMS["models"])}
MAX_ANS = 30
TAU_S = float(PARAMS["kernel_tau"])
TAU_LEN = float(PARAMS["tau_len"])

# --- калибровка λ: классификатор источника + таблицы «источник × терциль pred»
CLASSES = PARAMS["classes"]
LAM_LO = np.asarray(PARAMS["lam_lo_table"], dtype=np.float64)
LAM_HI = np.asarray(PARAMS["lam_hi_table"], dtype=np.float64)
EDGES = np.asarray(PARAMS["bucket_edges"], dtype=np.float64)
VOCAB_INDEX = {t: i for i, t in enumerate(json.loads((HERE / "vocab.json").read_text()))}
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")

WORD = re.compile(r"(?u)\b\w\w+\b")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def source_probas(prompts: list[str]) -> np.ndarray:
    """softmax(intercept + TF-IDF @ coef.T) — TF-IDF (sublinear, (1,2), l2) в чистом python."""
    n_rows, n_cols = len(prompts), len(VOCAB_INDEX)
    indices, indptr, data = [], [0], []
    for prompt in prompts:
        tokens = WORD.findall(strip_accents(prompt.lower()))
        counts: dict[int, int] = {}
        for token in tokens:
            index = VOCAB_INDEX.get(token)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        for a, b in zip(tokens, tokens[1:], strict=False):
            index = VOCAB_INDEX.get(a + " " + b)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        items = sorted(counts)
        norm = math.sqrt(math.fsum(((1.0 + math.log(counts[i])) * IDF[i]) ** 2 for i in items))
        for i in items:
            value = (1.0 + math.log(counts[i])) * IDF[i]
            data.append(value / norm if norm > 0.0 else value)
            indices.append(i)
        indptr.append(len(indices))
    from scipy.sparse import csr_matrix
    x = csr_matrix((np.asarray(data), np.asarray(indices, dtype=np.int64),
                    np.asarray(indptr, dtype=np.int64)), shape=(n_rows, n_cols))
    decision = np.asarray(x @ COEF.T) + INTERCEPT
    decision -= decision.max(axis=1, keepdims=True)
    exp = np.exp(decision)
    return exp / exp.sum(axis=1, keepdims=True)


class PerModel:
    """Индекс модели: эмбеддинги пула промптов, log-длины запросов и матрица ответов."""

    def __init__(self, model_ix: int) -> None:
        take = np.flatnonzero(MIDX == model_ix)
        self.pool = PIDX[take]
        self.emb = np.ascontiguousarray(EMB[self.pool])
        self.logtok = PTOK[take]
        n = len(self.pool)
        self.values = np.zeros((n, MAX_ANS), dtype=np.float64)
        self.base = np.zeros((n, MAX_ANS), dtype=np.float64)
        for i, slot in enumerate(take):
            a, b = OFFSETS[slot], OFFSETS[slot + 1]
            ys = np.log1p(VALUES[a:b].astype(np.float64))
            self.values[i, :len(ys)] = ys
            self.base[i, :len(ys)] = 1.0 / len(ys)


INDEX: dict[int, PerModel] = {}


def predict_group(pm: PerModel, qe: np.ndarray, qtok: np.ndarray) -> np.ndarray:
    """Строки одной модели; qe (nq, dim) нормированы, qtok (nq,) = log1p(input_tokens)."""
    sims = qe @ pm.emb.T
    kk = min(int(PARAMS["k"]), len(pm.pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rowsort = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rowsort, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)
    s = np.clip(np.take_along_axis(rowsort, order, axis=1).astype(np.float64), 0.0, None)
    w = np.exp((s - s[:, :1]) / TAU_S)
    dl = np.abs(pm.logtok[pos] - qtok[:, None])
    w = w * np.exp(-dl / TAU_LEN)
    v = pm.values[pos]
    bw = pm.base[pos] * w[..., None]
    v = v.reshape(len(pos), -1)
    bw = bw.reshape(len(pos), -1)
    sorted_ix = np.argsort(v, axis=1, kind="stable")
    vs = np.take_along_axis(v, sorted_ix, axis=1)
    cw = np.cumsum(np.take_along_axis(bw, sorted_ix, axis=1), axis=1)
    total = cw[:, -1:]
    out = []
    for q in (0.1, 0.5, 0.9):
        hit = cw >= q * total
        p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
        out.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
    lo = np.clip(out[0], 0.0, None)
    pred = out[1]
    hi = out[2]
    return np.stack([lo, pred, hi], axis=1)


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

    raw: dict[int, np.ndarray] = {}  # индекс строки батча -> (lo, pred, hi) log1p
    groups: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        mi = MODEL_IX.get(row["model"])
        if mi is not None:
            groups.setdefault(mi, []).append(i)
    for mi, idxs in groups.items():
        if mi not in INDEX:
            INDEX[mi] = PerModel(mi)
        tri = predict_group(INDEX[mi], emb_q[idxs], np.log1p(np.array(
            [float(rows[i]["input_tokens"]) for i in idxs], dtype=np.float64)))
        for j, i in enumerate(idxs):
            raw[i] = tri[j]

    # λ-калибровка: вероятности источника по тексту, терциль по pred.
    probas = source_probas([r["prompt"] for r in rows])
    answer: dict[str, dict[str, int]] = {}
    preds_log = np.array([raw[i][1] if i in raw else float("nan") for i in range(len(rows))])
    bucket = np.searchsorted(EDGES, preds_log, side="right")
    pick = np.arange(len(rows))
    lam_lo = (probas @ LAM_LO)[pick, bucket]
    lam_hi = (probas @ LAM_HI)[pick, bucket]
    for i, row in enumerate(rows):
        if i in raw:
            lo, pred, hi = raw[i]
            lo = pred - lam_lo[i] * (pred - lo)
            hi = pred + lam_hi[i] * (hi - pred)
            lo, pred, hi = (int(round(float(np.expm1(t)))) for t in (lo, pred, hi))
            lo, pred, hi = min(lo, pred), pred, max(hi, pred)
            answer[row["id"]] = {"pred": max(pred, 0), "lo": max(lo, 0), "hi": max(hi, 0)}
        else:  # неизвестная модель — фолбэк c4
            g_lo, g_pred, g_hi = PARAMS["global_quantiles_tokens"]
            answer[row["id"]] = {"pred": g_pred, "lo": g_lo, "hi": g_hi}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
