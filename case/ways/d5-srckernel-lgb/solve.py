"""d5-srckernel-lgb: как d4 (LightGBM с kNN-признаками + бленд + λ), но kNN-вес
соседя домножается на ядро источника match^0.4 (match = p источника строки ==
источника соседя, LR-вероятности × истинные источники train) — чатовые окрестности
очищаются от чужих источников. Эффект: CV 0.89732 -> 0.89175.

Протокол немодельного runner: stdin {"input": "<JSON батча>", ...}, stdout
{"answer": "<JSON {id: {pred, lo, hi}}>"} в токенах. Предсказание строки зависит
только от её собственного входа. Тайминг-класс d3 (2 эмбеддинга @256).

Механизм: медиана LGB b3 застряла на MAE 0.500–0.505 (семантический резерв, находки
B); kNN-тройки соседей несут этот сигнал (MAE 0.489). Шесть kNN-признаков строки —
lo/pred/hi соседей, s_max, mean|Δlog1p(input_tokens)|, mean weight — подаются В
LightGBM как регрессоры рядом с 70 базовыми + src-вероятностями + SVD100; бустер
учится комбинировать их с признаками строки (честный family-CV raw 0.94175 на
3-way, см. README). Поверх — смесь с сырыми kNN-тройками и λ(x) = Σ p_s(x)·λ[s, b(x)].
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
MODELS = {m: i for i, m in enumerate(PARAMS["models"])}
W_KNN = float(PARAMS["w_knn"])
LAM_LO = np.asarray(PARAMS["lam_lo_table"], dtype=np.float64)  # [source, bucket]
LAM_HI = np.asarray(PARAMS["lam_hi_table"], dtype=np.float64)
EDGES = np.asarray(PARAMS["bucket_edges"], dtype=np.float64)

# --- kNN-часть (как d3/c4)
EMB = np.load(HERE / "emb.npy").astype(np.float32)
PAIRS = np.load(HERE / "pairs.npz")
PIDX, MIDX = PAIRS["pidx"].astype(np.int64), PAIRS["midx"].astype(np.int64)
OFFSETS, VALUES = PAIRS["offsets"], PAIRS["values"]
PTOK = np.log1p(PAIRS["ptok"].astype(np.float64))
PSRC = PAIRS["psrc"].astype(np.int64)
MODEL_IX = {m: i for i, m in enumerate(PARAMS["models"])}
MAX_ANS = 30
TAU_S = float(PARAMS["kernel_tau"])
TAU_LEN = float(PARAMS["tau_len"])
SRC_EXP = float(PARAMS["src_exp"])

# --- LGB-часть (как b3/d3)
VOCAB = json.loads((HERE / "vocab.json").read_text())
VOCAB_INDEX = {term: i for i, term in enumerate(VOCAB)}
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")
COMPONENTS = np.load(HERE / "svd_components.npy")
BOOSTERS = {name: lgb.Booster(model_file=str(HERE / f"model_{name}.txt"))
            for name in ("lo", "pred", "hi")}


class PerModel:
    """Индекс модели: эмбеддинги пула промптов, log-длины запросов и матрица ответов."""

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
    """Блок из 6 kNN-признаков (lo, pred, hi, s_max, mean|Δlog|, mean weight), log1p.
    Ядро источника: вес соседя *= match^SRC_EXP, match = p(источник строки ==
    источник соседя) по LR-вероятностям строки."""
    sims = qe @ pm.emb.T
    kk = min(int(PARAMS["k"]), len(pm.pool))
    part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
    rowsort = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-rowsort, axis=1, kind="stable")
    pos = np.take_along_axis(part, order, axis=1)
    s = np.clip(np.take_along_axis(rowsort, order, axis=1).astype(np.float64), 0.0, None)
    w = np.exp((s - s[:, :1]) / TAU_S)
    dl = np.abs(pm.logtok[pos] - qtok[:, None])
    wf = w * np.exp(-dl / TAU_LEN)
    match = np.take_along_axis(q_prob, pm.src[pos], axis=1)
    wf = wf * match ** SRC_EXP
    v = pm.values[pos]
    bw = pm.base[pos] * wf[..., None]
    v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
    sorted_ix = np.argsort(v, axis=1, kind="stable")
    vs = np.take_along_axis(v, sorted_ix, axis=1)
    cw = np.cumsum(np.take_along_axis(bw, sorted_ix, axis=1), axis=1)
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

    # Вероятности источника (TF-IDF один раз) — нужны и kNN-ядру, и LGB
    tfidf = runtime.batch_tfidf([r["prompt"] for r in rows], VOCAB_INDEX, IDF)
    x_text = runtime.sparse_rows(tfidf, len(rows), len(VOCAB))
    probas = runtime.source_probas(x_text, COEF, INTERCEPT)

    # kNN-признаки (с ядром источника); неизвестная модель -> глобальные квантили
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
    svd = runtime.svd_project(x_text, COMPONENTS).astype(np.float32)
    feature_rows = []
    for i, row in enumerate(rows):
        feats = runtime.row_features(row["prompt"], row["model"], row["input_tokens"])
        feats.pop("model")
        feats.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(CLASSES)})
        feats.update({"knn_lo": float(knn[i, 0]), "knn_pred": float(knn[i, 1]),
                      "knn_hi": float(knn[i, 2]), "knn_smax": float(knn[i, 3]),
                      "knn_dlog": float(knn[i, 4]), "knn_wmean": float(knn[i, 5])})
        feature_rows.append(feats)
    base_names = sorted(feature_rows[0])
    assert base_names + ["model_code"] + [f"svd{i}" for i in range(svd.shape[1])] == \
        PARAMS["feature_names"], "расхождение порядка признаков с params.json"
    x = np.concatenate([
        np.array([[f[k] for k in base_names] + [float(MODELS.get(r["model"], 0))]
                  for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32),
        svd], axis=1)
    lgb_tri = np.column_stack([BOOSTERS[name].predict(x) for name in ("lo", "pred", "hi")])
    lgb_tri.sort(axis=1)

    # Смесь с сырыми kNN-тройками + λ-калибровка
    blend = W_KNN * knn[:, :3] + (1.0 - W_KNN) * lgb_tri
    blend.sort(axis=1)
    bucket = np.searchsorted(EDGES, blend[:, 1], side="right")
    pick = np.arange(len(rows))
    lam_lo = (probas @ LAM_LO)[pick, bucket]
    lam_hi = (probas @ LAM_HI)[pick, bucket]
    blend[:, 0] = blend[:, 1] - lam_lo * (blend[:, 1] - blend[:, 0])
    blend[:, 2] = blend[:, 1] + lam_hi * (blend[:, 2] - blend[:, 1])

    answer: dict[str, dict[str, int]] = {}
    for i, row in enumerate(rows):
        lo, pred, hi = (int(round(float(np.expm1(t)))) for t in blend[i])
        lo, pred, hi = min(lo, pred), pred, max(hi, pred)
        answer[row["id"]] = {"pred": max(pred, 0), "lo": max(lo, 0), "hi": max(hi, 0)}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
