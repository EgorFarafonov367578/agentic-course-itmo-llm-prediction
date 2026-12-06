"""CV кросс-модельного kNN: соседи из всех моделей с калибровкой на целевую модель.

Идея: корреляция медиан между моделями ~0.75; ответы соседнего запроса другими моделями
переносятся на целевую модель картой (z-нормировка или аффинная по медианам пар) и добавляются
в пул с весом lam × kernel(sim). Соседи той же модели — вес 1.0. Память: обработка чанками.

Запуск: .../.venv/bin/python cases/ar09/analysis/c/cv_cross.py --emb ... --sweep
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_ANS = 30
CHUNK = 200


def load_data(emb_path: str):
    cache = json.loads((HERE / "cache.json").read_text())
    prompts = cache["prompts"]
    pidx = {p: i for i, p in enumerate(prompts)}
    models = sorted({r["model"] for r in cache["rows"]})
    midx = {m: i for i, m in enumerate(models)}
    n_p, n_m = len(prompts), len(models)
    values = np.full((n_p, n_m, MAX_ANS), np.nan)
    counts = np.zeros((n_p, n_m), dtype=np.int64)
    rows = []
    prompt_fold = np.zeros(n_p, dtype=np.int64)
    for r in cache["rows"]:
        ys = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        p, m = pidx[r["prompt_id"]], midx[r["model"]]
        values[p, m, :len(ys)] = ys
        counts[p, m] = len(ys)
        rows.append((p, m, ys))
        prompt_fold[p] = r["fold"]
    emb = np.load(emb_path).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    return prompts, models, values, counts, rows, emb, prompt_fold


def fit_maps(values, counts, pool_mask):
    """mu/sigma моделей на пуле и пер-(m'->m) аффинные карты по медианам пар."""
    n_m = values.shape[1]
    mu = np.zeros(n_m)
    sd = np.ones(n_m)
    med = np.full(values.shape[:2], np.nan)
    ans_range = np.arange(MAX_ANS)
    for m in range(n_m):
        have = pool_mask & (counts[:, m] > 0)
        mask = counts[have, m][:, None] > ans_range[None, :]
        vals = values[have, m, :][mask]
        mu[m] = vals.mean()
        sd[m] = vals.std()
        med[have, m] = np.nanmedian(np.where(mask, values[have, m, :], np.nan), axis=1)
    a = np.ones((n_m, n_m))
    b = np.zeros((n_m, n_m))
    for m in range(n_m):
        for mp in range(n_m):
            if mp == m:
                continue
            both = pool_mask & (counts[:, m] > 0) & (counts[:, mp] > 0)
            if both.sum() < 100:
                continue
            x, y = med[both, mp], med[both, m]
            good = ~(np.isnan(x) | np.isnan(y))
            x, y = x[good], y[good]
            a[m, mp] = np.cov(x, y)[0, 1] / np.var(x)
            b[m, mp] = y.mean() - a[m, mp] * x.mean()
    return mu, sd, a, b


def run_group(blocks, maps, values, counts, k, map_mode, cfgs, tau=0.10):
    """Конфиги с общими (k, map): сортировка одного чанка переиспользуется."""
    n_m = values.shape[1]
    ans_range = np.arange(MAX_ANS)[None, None, :]
    preds_by = {i: {} for i in range(len(cfgs))}
    for (f, m), bl in blocks.items():
        mu, sd, a, b = maps[f]
        for start in range(0, len(bl["quer"]), CHUNK):
            stop = min(start + CHUNK, len(bl["quer"]))
            pos = bl["top_pos"][start:stop, :k]                     # (nq, k)
            sims = bl["top_sim"][start:stop, :k].astype(np.float64)
            w_prompt = np.exp((sims - sims[:, :1]) / tau)           # (nq, k)
            v = values[bl["pool"][pos]]                             # (nq, k, n_m, MAX_ANS)
            c = counts[bl["pool"][pos]]
            valid = c[..., None] > ans_range
            if map_mode == "z":
                v = (v - mu[None, None, :, None]) * (sd[m] / sd)[None, None, :, None] + mu[m]
            else:
                v = v * a[m][None, None, :, None] + b[m][None, None, :, None]
            n_avail = (c > 0).sum(axis=2)                           # (nq, k)
            nq = stop - start
            v = np.where(valid, v, np.inf).reshape(nq, -1)
            base = ((1.0 / np.maximum(c, 1))[..., None] * valid).reshape(nq, -1)
            order = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, order, axis=1)
            base_o = np.take_along_axis(base, order, axis=1)
            w_prompt_o = np.take_along_axis(
                np.repeat(w_prompt, n_m * MAX_ANS, axis=1), order, axis=1)
            # модель каждого слота: шаблон одинаков для всех запросов чанка.
            # ВАЖНО: маску тоже переставляем в порядок сортировки (order), иначе она
            # применяется к чужим слотам (баг первой версии — веса перемешивались).
            model_t = np.broadcast_to(np.arange(n_m)[None, None, :, None],
                                      (1, pos.shape[1], n_m, MAX_ANS)).reshape(1, -1)
            same_t = np.broadcast_to((model_t == m).astype(np.float64), base_o.shape)
            same_o = np.take_along_axis(same_t, order, axis=1)
            n_avail_o = np.take_along_axis(
                np.repeat(n_avail, n_m * MAX_ANS, axis=1), order, axis=1)
            for ci, cfg in enumerate(cfgs):
                lam, norm_pairs = cfg["lam"], cfg["norm_pairs"]
                w_ans = (same_o if lam == 1.0 else np.where(same_o > 0, 1.0, lam)) * w_prompt_o * base_o
                if norm_pairs:
                    w_ans = w_ans / np.maximum(n_avail_o, 1)
                cw = np.cumsum(w_ans, axis=1)
                total = cw[:, -1:]
                out = []
                for q in (0.1, 0.5, 0.9):
                    hit = cw >= q * total
                    p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
                    out.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
                lo, pred, hi = out
                for i in range(nq):
                    preds_by[ci][(int(bl["quer"][start + i]), m)] = \
                        (float(lo[i]), float(pred[i]), float(hi[i]))
    return preds_by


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
    parser.add_argument("--kmax", type=int, default=100)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--configs", default=None)
    args = parser.parse_args()

    prompts, models, values, counts, rows, emb, prompt_fold = load_data(args.emb)
    t0 = time.time()
    blocks = {}
    maps = {}
    n_m = len(models)
    for f in range(5):
        pool_mask = prompt_fold != f
        pool = np.flatnonzero(pool_mask)
        quer_all = np.flatnonzero(~pool_mask)
        sims_all = emb[quer_all] @ emb[pool].T
        k = min(args.kmax, len(pool))
        part = np.argpartition(-sims_all, k - 1, axis=1)[:, :k]
        rowsort = np.take_along_axis(sims_all, part, axis=1)
        order = np.argsort(-rowsort, axis=1, kind="stable")
        top_pos = np.take_along_axis(part, order, axis=1)
        top_sim = np.take_along_axis(rowsort, order, axis=1)
        for m in range(n_m):
            sel = counts[quer_all, m] > 0
            blocks[(f, m)] = dict(quer=quer_all[sel], top_pos=top_pos[sel], top_sim=top_sim[sel], pool=pool)
        maps[f] = fit_maps(values, counts, pool_mask)
        print(f"fold {f} blocks+maps in {time.time()-t0:.1f}s", flush=True)

    if args.configs is None and not args.sweep:
        configs = [{"k": 50, "map": "z", "lam": 0.0, "norm_pairs": True}]
    elif args.sweep:
        configs = [{"k": k, "map": mp, "lam": lam, "norm_pairs": np_}
                   for k in (25, 50)
                   for mp in ("z", "med")
                   for lam in (0.0, 0.35, 0.7, 1.0)
                   for np_ in (True, False)]
    else:
        configs = json.loads(args.configs)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for i, cfg in enumerate(configs):
        groups[(cfg["k"], cfg["map"])].append((i, cfg))

    results = [None] * len(configs)
    for (k, map_mode), items in groups.items():
        t0 = time.time()
        preds_by = run_group(blocks, maps, values, counts, k, map_mode, [c for _, c in items])
        print(f"group k={k} map={map_mode}: {time.time()-t0:.1f}s", flush=True)
        for (i, cfg), preds in zip(items, [preds_by[j] for j in range(len(items))]):
            agg = score_rows(preds, rows)
            agg.update(cfg)
            results[i] = agg
            print(json.dumps(agg), flush=True)
    results = [r for r in results if r]
    results.sort(key=lambda r: r["score"])
    print("\nTOP-10:", flush=True)
    for r in results[:10]:
        print(json.dumps(r), flush=True)
    (HERE / ("sweep_cross_%s.json" % Path(args.emb).stem)).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
