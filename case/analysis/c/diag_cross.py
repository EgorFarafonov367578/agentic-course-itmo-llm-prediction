"""Диагностика расхождения cv_knn и cv_cross lam=0 на одной модели/фолде.

Сравнивает предсказания per-row: cv_knn (пул = промпты с ответами модели m) против
cv_cross lam=0 (пул = все промпты, вес только same-model ответам).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


cv_knn = load("cv_knn_mod", HERE / "cv_knn.py")
cv_cross = load("cv_cross_mod", HERE / "cv_cross.py")

emb_path = str(HERE / "emb_all-MiniLM-L6-v2.npy")
prompts, models, pair, pair_q, rows, emb, prompt_fold = cv_knn.load_data(emb_path)
prompts2, models2, values, counts, rows2, emb2, prompt_fold2 = cv_cross.load_data(emb_path)
assert models == models2 and len(rows) == len(rows2)

m_name = "Qwen/Qwen2.5-7B-Instruct-1M"
m = models.index(m_name)
f = 0

# --- cv_knn путь ---
blocks = cv_knn.build_blocks(models, pair, emb, prompt_fold, kmax=50)
b = blocks[(f, m)]
pos = b["top_pos"][:, :50]
sims = b["top_sim"][:, :50].astype(np.float64)
w = np.exp((sims - sims[:, :1]) / 0.10)
v = b["values"][pos]
bw = b["base"][pos] * w[..., None]
v = v.reshape(len(pos), -1)
bw = bw.reshape(len(pos), -1)
order = np.argsort(v, axis=1, kind="stable")
vs = np.take_along_axis(v, order, axis=1)
cw = np.cumsum(np.take_along_axis(bw, order, axis=1), axis=1)
total = cw[:, -1:]
knn_q = []
for q in (0.1, 0.5, 0.9):
    hit = cw >= q * total
    p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
    knn_q.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
knn_q = np.stack(knn_q, axis=1)  # (nq, 3)

# --- cv_cross путь (lam=0, map=z) ---
pool_mask = prompt_fold2 != f
pool = np.flatnonzero(pool_mask)
quer_all = np.flatnonzero(~pool_mask)
sel = counts[quer_all, m] > 0
quer = quer_all[sel]
sims_all = emb2[quer] @ emb2[pool].T
part = np.argpartition(-sims_all, 49, axis=1)[:, :50]
rowsort = np.take_along_axis(sims_all, part, axis=1)
order2 = np.argsort(-rowsort, axis=1, kind="stable")
top_pos = np.take_along_axis(part, order2, axis=1)
top_sim = np.take_along_axis(rowsort, order2, axis=1)

n_m = len(models)
MAX_ANS = 30
ans_range = np.arange(MAX_ANS)[None, None, :]
w_prompt = np.exp((top_sim.astype(np.float64) - top_sim[:, :1].astype(np.float64)) / 0.10)
vv = values[pool[top_pos]]
c = counts[pool[top_pos]]
valid = c[..., None] > ans_range
n_avail = (c > 0).sum(axis=2)
nq = len(quer)
vv2 = np.where(valid, vv, np.inf).reshape(nq, -1)
base = ((1.0 / np.maximum(c, 1))[..., None] * valid).reshape(nq, -1)
o2 = np.argsort(vv2, axis=1, kind="stable")
vs2 = np.take_along_axis(vv2, o2, axis=1)
base_o = np.take_along_axis(base, o2, axis=1)
w_o = np.take_along_axis(np.repeat(w_prompt, n_m * MAX_ANS, axis=1), o2, axis=1)
model_t = np.broadcast_to(np.arange(n_m)[None, None, :, None],
                          (1, top_pos.shape[1], n_m, MAX_ANS)).reshape(1, -1)
same_t = (model_t == m).astype(np.float64)
n_avail_o = np.take_along_axis(np.repeat(n_avail, n_m * MAX_ANS, axis=1), o2, axis=1)
w_ans = np.where(same_t > 0, 1.0, 0.0) * w_o * base_o
cw2 = np.cumsum(w_ans, axis=1)
total2 = cw2[:, -1:]
cross_q = []
for q in (0.1, 0.5, 0.9):
    hit = cw2 >= q * total2
    p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs2.shape[1] - 1)
    cross_q.append(np.take_along_axis(vs2, p[:, None], axis=1)[:, 0])
cross_q = np.stack(cross_q, axis=1)

# --- сравнение ---
assert (b["quer"] == quer).all(), "наборы запросов differ"
d = np.abs(knn_q - cross_q)
print(json.dumps({
    "model": m_name, "fold": f, "queries": int(len(quer)),
    "mean_abs_diff_pred": float(d[:, 1].mean()), "max_abs_diff_pred": float(d[:, 1].max()),
    "mean_abs_diff_lo": float(d[:, 0].mean()), "mean_abs_diff_hi": float(d[:, 2].mean()),
    "n_diff_over_0.01": int((d > 0.01).any(axis=1).sum()),
}))
# сколько соседей с ответами модели в глобальном top-50
same_cov = (counts[pool[top_pos], m] > 0).sum(axis=1)
print("neighbors with model answers (of 50):", float(same_cov.mean()), "min", int(same_cov.min()))
