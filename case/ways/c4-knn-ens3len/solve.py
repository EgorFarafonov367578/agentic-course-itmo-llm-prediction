"""c4-knn-ens3len: kNN по ансамблю трёх эмбеддингов + ядро длины запроса, соседи той же модели.

Протокол немодельного runner: stdin {"input": "<JSON батча>", ...}, stdout {"answer": "..."}.
Промпт кодируется тремя моделями образца runner (e5 — с префиксом "query: "), все с
max_seq_length 256; нормированные части конкатенируются / sqrt(3) — косинус в объединённом
пространстве равен среднему трёх косинусов. k ближайших по косинусу train-промптов с ответами
той же модели; вес пары = exp((s − s_max)/kernel_tau) × exp(−|Δ log1p(input_tokens)|/tau_len)
— близость длины запроса в токенах той же модели. Взвешенные квантили 0.1/0.5/0.9 объединения
ответов в log1p (вес ответа — вес/k_пары), калибровка интервала a_lo/a_hi вокруг pred.
Предсказание строки зависит только от её входа.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "params.json").read_text())
EMB = np.load(HERE / "emb.npy").astype(np.float32)  # (P, 3*dim), нормированные
PAIRS = np.load(HERE / "pairs.npz")
PIDX, MIDX = PAIRS["pidx"].astype(np.int64), PAIRS["midx"].astype(np.int64)
OFFSETS, VALUES = PAIRS["offsets"], PAIRS["values"]
PTOK = np.log1p(PAIRS["ptok"].astype(np.float64))  # log1p(input_tokens) пары
MODEL_IX = {m: i for i, m in enumerate(PARAMS["models"])}
MAX_ANS = 30
A_LO, A_HI = float(PARAMS["a_lo"]), float(PARAMS["a_hi"])
TAU_S = float(PARAMS["kernel_tau"])
TAU_LEN = float(PARAMS["tau_len"])


class PerModel:
    """Индекс модели: эмбеддинги пула промптов, log-длины запросов и матрица ответов."""

    def __init__(self, model_ix: int) -> None:
        take = np.flatnonzero(MIDX == model_ix)
        self.pool = PIDX[take]                     # индексы промптов (возрастают)
        slots = take                               # пары отсортированы по (pidx, midx)
        self.emb = np.ascontiguousarray(EMB[self.pool])
        self.logtok = PTOK[take]
        n = len(self.pool)
        self.values = np.zeros((n, MAX_ANS), dtype=np.float64)
        self.base = np.zeros((n, MAX_ANS), dtype=np.float64)
        for i, slot in enumerate(slots):
            a, b = OFFSETS[slot], OFFSETS[slot + 1]
            ys = np.log1p(VALUES[a:b].astype(np.float64))
            self.values[i, :len(ys)] = ys
            self.base[i, :len(ys)] = 1.0 / len(ys)


INDEX: dict[int, PerModel] = {}


def predict_group(pm: PerModel, qe: np.ndarray, qtok: np.ndarray) -> np.ndarray:
    """Строки одной модели; qe (nq, dim) нормированы, qtok (nq,) = log1p(input_tokens). (nq, 3) log1p."""
    sims = qe @ pm.emb.T
    kk = min(int(PARAMS["k"]), len(pm.pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rowsort = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rowsort, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)          # (nq, k)
    s = np.clip(np.take_along_axis(rowsort, order, axis=1).astype(np.float64), 0.0, None)
    w = np.exp((s - s[:, :1]) / TAU_S)                      # ядро близости
    dl = np.abs(pm.logtok[pos] - qtok[:, None])             # |Δ log длины запроса|
    w = w * np.exp(-dl / TAU_LEN)                           # ядро длины
    v = pm.values[pos]                                      # (nq, k, MAX_ANS)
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
    # калибровка интервала: сузить/расширить относительно pred, порядок сохраняется
    lo = pred - A_LO * (pred - lo)
    hi = pred + A_HI * (hi - pred)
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

    answer: dict[str, dict[str, int]] = {}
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
            lo, pred, hi = (int(round(float(np.expm1(t)))) for t in tri[j])
            lo, pred, hi = min(lo, pred), pred, max(hi, pred)
            answer[rows[i]["id"]] = {"pred": max(pred, 0), "lo": max(lo, 0), "hi": max(hi, 0)}
    lo, pred, hi = PARAMS["global_quantiles_tokens"]
    for row in rows:
        if row["id"] not in answer:  # неизвестная модель
            answer[row["id"]] = {"pred": pred, "lo": lo, "hi": hi}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
