"""CV по семействам для kNN-подхода направления C (векторизованный).

fold = int(sha256(b"ar09-c1-cv:" + family_id).hexdigest()[:8], 16) % 5 — совпадает с prepare.py.
Соседи только из фолдов != f, той же модели. Предсказание — взвешенные квантили объединения
ответов соседей (вес пары w_j, ответа w_j/k_j) или среднее пер-парных квантилей.

Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/c/cv_knn.py --emb ... --sweep
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_ANS = 30  # максимум ответов у пары (после склейки повторов)


def load_data(emb_path: str):
    cache = json.loads((HERE / "cache.json").read_text())
    prompts = cache["prompts"]
    pidx = {p: i for i, p in enumerate(prompts)}
    models = sorted({r["model"] for r in cache["rows"]})
    midx = {m: i for i, m in enumerate(models)}
    pair = {}
    rows = []
    prompt_fold = np.zeros(len(prompts), dtype=np.int64)
    for r in cache["rows"]:
        ys = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        key = (pidx[r["prompt_id"]], midx[r["model"]])
        pair[key] = ys
        rows.append((key[0], key[1], ys))
        prompt_fold[key[0]] = r["fold"]
    emb = np.load(emb_path).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    pair_q = {}  # (p, m) -> пер-парные квантили для метода 'avg'
    for key, ys in pair.items():
        n = len(ys)
        pair_q[key] = (ys[max(0, int(np.ceil(0.1 * n)) - 1)],
                       ys[max(0, int(np.ceil(0.5 * n)) - 1)],
                       ys[max(0, int(np.ceil(0.9 * n)) - 1)])
    return prompts, models, pair, pair_q, rows, emb, prompt_fold


def build_blocks(models, pair, emb, prompt_fold, kmax=200):
    """Блок (fold, model): пул промптов фолдов != f с ответами модели m, значения и top-kmax."""
    blocks = {}
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair if mm == m), dtype=np.int64)
        for f in range(5):
            pool = have[prompt_fold[have] != f]
            quer = have[prompt_fold[have] == f]
            if len(quer) == 0:
                continue
            values = np.zeros((len(pool), MAX_ANS), dtype=np.float64)
            base = np.zeros((len(pool), MAX_ANS), dtype=np.float64)
            for i, p in enumerate(pool):
                ys = pair[(int(p), m)]
                values[i, :len(ys)] = ys
                base[i, :len(ys)] = 1.0 / len(ys)
            sims = emb[quer] @ emb[pool].T
            k = min(kmax, len(pool))
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            rowsort = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-rowsort, axis=1, kind="stable")
            top_pos = np.take_along_axis(part, order, axis=1)  # позиции в pool
            top_sim = np.take_along_axis(rowsort, order, axis=1)
            blocks[(f, m)] = dict(quer=quer, values=values, base=base,
                                  top_pos=top_pos.astype(np.int64), top_sim=top_sim.astype(np.float32))
    return blocks


KERNELS = {
    "uniform": lambda s: np.ones_like(s),
    "sim": lambda s: np.clip(s, 0.0, None),
    "sim2": lambda s: np.clip(s, 0.0, None) ** 2,
    "sim3": lambda s: np.clip(s, 0.0, None) ** 3,
    "sim4": lambda s: np.clip(s, 0.0, None) ** 4,
    "exp02": lambda s: np.exp((s - s[..., :1]) / 0.02),
    "exp05": lambda s: np.exp((s - s[..., :1]) / 0.05),
    "exp10": lambda s: np.exp((s - s[..., :1]) / 0.10),
}


def predict_blocks(blocks, k, kernel, method):
    """Возвращает preds[(prompt_idx, model_idx)] = (lo, pred, hi) в log1p."""
    preds = {}
    kf = KERNELS[kernel]
    for (f, m), b in blocks.items():
        pos = b["top_pos"][:, :k]                      # (nq, k)
        sims = b["top_sim"][:, :k].astype(np.float64)  # (nq, k)
        w = kf(sims)                                    # (nq, k)
        if method == "pooled":
            v = b["values"][pos]                                      # (nq, k, MAX_ANS)
            bw = b["base"][pos] * w[..., None]
            v = v.reshape(len(pos), -1)
            bw = bw.reshape(len(pos), -1)
            order = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, order, axis=1)
            cw = np.cumsum(np.take_along_axis(bw, order, axis=1), axis=1)
            total = cw[:, -1:]
            out = []
            for q in (0.1, 0.5, 0.9):
                hit = cw >= q * total
                p = hit.argmax(axis=1)
                p = np.where(hit.any(axis=1), p, vs.shape[1] - 1)
                out.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
            lo, pred, hi = out
        else:  # avg пер-парных квантилей: считаем прямо из значений пар
            v = b["values"][pos]
            bw = b["base"][pos]
            n_ans = (bw > 0).sum(axis=2)
            qs = []
            for q in (0.1, 0.5, 0.9):
                idx = np.maximum(np.minimum(np.ceil(q * n_ans).astype(int) - 1, n_ans - 1), 0)
                qs.append(np.take_along_axis(v, idx[..., None], axis=2)[..., 0])
            wsum = w.sum(axis=1)
            lo = (qs[0] * w).sum(axis=1) / wsum
            pred = (qs[1] * w).sum(axis=1) / wsum
            hi = (qs[2] * w).sum(axis=1) / wsum
        for i, p in enumerate(b["quer"]):
            preds[(int(p), m)] = (float(lo[i]), float(pred[i]), float(hi[i]))
    return preds


def score_rows(preds, rows):
    tot = mae = width = 0.0
    cov = n = 0
    for (p, m, ys) in rows:
        lo, pred, hi = preds[(p, m)]
        u = ys - pred
        mae += float(np.mean(np.abs(u)))
        tot += float(np.mean(np.abs(u) + 2 * np.maximum(0.1 * (ys - lo), 0.9 * (lo - ys))
                             + 2 * np.maximum(0.9 * (ys - hi), 0.1 * (hi - ys))))
        cov += float(np.mean((ys >= lo) & (ys <= hi)))
        width += hi - lo
        n += 1
    return {"score": tot / n, "mae": mae / n, "coverage": cov / n, "width": width / n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", default=str(HERE / "emb_all-MiniLM-L6-v2.npy"))
    parser.add_argument("--kmax", type=int, default=200)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--configs", default=None, help="JSON-список [{k,kernel,method},...]")
    args = parser.parse_args()

    prompts, models, pair, pair_q, rows, emb, prompt_fold = load_data(args.emb)
    t0 = time.time()
    blocks = build_blocks(models, pair, emb, prompt_fold, args.kmax)
    print(f"blocks built in {time.time()-t0:.1f}s", flush=True)

    if args.configs is None and not args.sweep:
        configs = [{"k": 20, "kernel": "sim2", "method": "pooled"}]
    elif args.sweep:
        configs = [{"k": k, "kernel": kn, "method": me}
                   for me in ("pooled", "avg")
                   for kn in ("uniform", "sim", "sim2", "sim3", "sim4", "exp02", "exp05", "exp10")
                   for k in (3, 5, 10, 20, 50, 100, 200)]
    else:
        configs = json.loads(args.configs)

    results = []
    for cfg in configs:
        t0 = time.time()
        preds = predict_blocks(blocks, cfg["k"], cfg["kernel"], cfg["method"])
        agg = score_rows(preds, rows)
        agg.update(cfg, sec=round(time.time() - t0, 1))
        results.append(agg)
        print(json.dumps(agg), flush=True)
    results.sort(key=lambda r: r["score"])
    print("\nTOP-10:", flush=True)
    for r in results[:10]:
        print(json.dumps(r), flush=True)
    (HERE / ("sweep_result_%s.json" % Path(args.emb).stem)).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
