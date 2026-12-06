"""CV-эксперимент: input_tokens в ядре kNN (направление C, гипотеза B из findings п.8).

Механизм: kNN сейчас игнорирует длину запроса; соседи с сильно другой длиной промпта
(в токенах той же модели) могут иметь другое распределение длины ответа. К весу ядра
добавляется множитель exp(−|Δlog len|/τ_l) или жёсткий фильтр |Δlog len| > C → вес 0.
База: e5_pref, k=20, exp10, pooled (конфиг c2-knn-e5), затем лучший вариант + сетка калибровки.

Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/c/cv_lenkernel.py
"""
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_ANS = 30
K, KERNEL_TAU = 20, 0.10


def load(emb_path=None):
    cache = json.loads((HERE / "cache.json").read_text())
    prompts = cache["prompts"]
    pidx = {p: i for i, p in enumerate(prompts)}
    models = sorted({r["model"] for r in cache["rows"]})
    midx = {m: i for i, m in enumerate(models)}
    pair, pair_tok = {}, {}
    rows, prompt_fold = [], np.zeros(len(prompts), dtype=np.int64)
    for r in cache["rows"]:
        ys = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        key = (pidx[r["prompt_id"]], midx[r["model"]])
        pair[key] = ys
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        rows.append((key[0], key[1], ys))
        prompt_fold[key[0]] = r["fold"]
    path = Path(emb_path) if emb_path else HERE / "emb_multilingual-e5-small_pref.npy"
    emb = np.load(path).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    return models, pair, pair_tok, rows, emb, prompt_fold


def build_blocks(models, pair, pair_tok, emb, prompt_fold):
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
            pool_logtok = np.zeros(len(pool), dtype=np.float64)
            for i, p in enumerate(pool):
                ys = pair[(int(p), m)]
                values[i, :len(ys)] = ys
                base[i, :len(ys)] = 1.0 / len(ys)
                pool_logtok[i] = pair_tok[(int(p), m)]
            quer_logtok = np.array([pair_tok[(int(p), m)] for p in quer])
            sims = emb[quer] @ emb[pool].T
            k = min(200, len(pool))
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            rowsort = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-rowsort, axis=1, kind="stable")
            blocks[(f, m)] = dict(
                quer=quer, quer_logtok=quer_logtok, values=values, base=base,
                pool_logtok=pool_logtok,
                top_pos=np.take_along_axis(part, order, axis=1).astype(np.int64),
                top_sim=np.take_along_axis(rowsort, order, axis=1).astype(np.float32))
    return blocks


def predict(blocks, k, mode, param):
    """mode: none | mul (exp(−|Δlog|/τ)) | filt (0 при |Δlog|>C). Возвращает preds[(p,m)]=(lo,pred,hi)."""
    preds = {}
    for (f, m), b in blocks.items():
        pos = b["top_pos"][:, :k]
        sims = b["top_sim"][:, :k].astype(np.float64)
        w = np.exp((sims - sims[:, :1]) / KERNEL_TAU)
        if mode != "none":
            dl = np.abs(b["pool_logtok"][pos] - b["quer_logtok"][:, None])
            mult = np.exp(-dl / param) if mode == "mul" else (dl <= param).astype(np.float64)
            wf = w * mult
            empty = wf.sum(axis=1) <= 0  # фильтр обнулил всё — строка без него
            if empty.any():
                wf[empty] = w[empty]
            w = wf
        v = b["values"][pos]
        bw = b["base"][pos] * w[..., None]
        v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
        order = np.argsort(v, axis=1, kind="stable")
        vs = np.take_along_axis(v, order, axis=1)
        cw = np.cumsum(np.take_along_axis(bw, order, axis=1), axis=1)
        total = cw[:, -1:]
        out = []
        for q in (0.1, 0.5, 0.9):
            hit = cw >= q * total
            p = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
            out.append(np.take_along_axis(vs, p[:, None], axis=1)[:, 0])
        lo, pred, hi = out
        if (total[:, 0] <= 0).any():  # фильтр обнулил все веса — расширяем окрестность
            raise RuntimeError("empty pool after filter")
        for i, p in enumerate(b["quer"]):
            preds[(int(p), m)] = (float(lo[i]), float(pred[i]), float(hi[i]))
    return preds


def score(preds, rows):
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
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", default=str(HERE / "emb_multilingual-e5-small_pref.npy"))
    parser.add_argument("--calib", action="store_true",
                        help="сетка калибровки a_lo×a_hi на лучшем конфиге")
    args = parser.parse_args()

    models, pair, pair_tok, rows, emb, prompt_fold = load(Path(args.emb))
    t0 = time.time()
    blocks = build_blocks(models, pair, pair_tok, emb, prompt_fold)
    print(f"blocks in {time.time()-t0:.1f}s", flush=True)
    results = []
    for k in (10, 15, 20, 30, 50):
        for mode, param in ([("none", 0.0)]
                            + [("mul", t) for t in (0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0)]
                            + [("filt", c) for c in (0.7, 1.0, 1.5, 2.0)]):
            preds = predict(blocks, k, mode, param)
            agg = score(preds, rows)
            agg.update(k=k, mode=mode, param=param)
            results.append(agg)
            print(json.dumps(agg), flush=True)
    results.sort(key=lambda r: r["score"])
    print("\nTOP-5:")
    for r in results[:5]:
        print(json.dumps(r))
    stem = Path(args.emb).stem
    (HERE / f"lenkernel_result_{stem}.json").write_text(json.dumps(results, indent=1))

    if args.calib:
        best = results[0]
        preds = predict(blocks, best["k"], best["mode"], best["param"])
        calib = []
        grid = [round(float(a), 2) for a in np.arange(0.6, 1.45, 0.05)]
        for a_lo in grid:
            for a_hi in grid:
                cpreds = {key: (pred - a_lo * (pred - lo), pred, pred + a_hi * (hi - pred))
                          for key, (lo, pred, hi) in preds.items()}
                agg = score(cpreds, rows)
                agg.update(a_lo=a_lo, a_hi=a_hi)
                calib.append(agg)
        calib.sort(key=lambda r: r["score"])
        print("\nCALIB TOP-5:")
        for r in calib[:5]:
            print(json.dumps(r))
        (HERE / f"lencalib_result_{stem}.json").write_text(json.dumps(calib, indent=1))


if __name__ == "__main__":
    main()
