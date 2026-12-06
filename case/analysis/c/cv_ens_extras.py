"""Надстройки над CV-предсказаниями kNN на ансамблевых эмбеддингах: калибровка интервалов
и фолбэк на квантили модели при слабом лучшем соседе.

Считает предсказания один раз (k/kernel из аргументов), затем:
1) сетка a_lo × a_hi (масштаб lo/hi вокруг pred в log1p);
2) фолбэк: если s_max < tau, строка предсказается взвешенными квантилями своей модели
   (посчитанными по фолдам != f честно);
3) лучшие комбинации.

Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/c/cv_ens_extras.py --emb emb_ens-minilm-bge.npy
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cv_knn_mod", HERE / "cv_knn.py")
cv_knn = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(cv_knn)


def model_quantiles_cv(rows, prompt_fold, models):
    """Взвешенные квантили 0.1/0.5/0.9 по каждой модели, честно: пул = строки фолдов != f."""
    out: dict[int, dict[int, tuple[float, float, float]]] = {}
    rows_by_m: dict[int, list] = {}
    for r in rows:
        rows_by_m.setdefault(r[1], []).append(r)
    for m, rs in rows_by_m.items():
        for f in range(5):
            pool = [r for r in rs if prompt_fold[r[0]] != f]
            vals, ws = [], []
            for (_, _, ys) in pool:
                vals.extend(ys.tolist())
                ws.extend([1.0 / len(ys)] * len(ys))
            v, w = np.array(vals), np.array(ws)
            q = cv_knn.KERNELS  # noqa: F841 (просто чтобы импорт использовался)
            order = np.argsort(v, kind="stable")
            vv, cw = v[order], np.cumsum(w[order])
            out.setdefault(f, {})[m] = tuple(
                float(vv[min(np.searchsorted(cw, qq * cw[-1]), len(vv) - 1)]) for qq in (0.1, 0.5, 0.9))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", default=str(HERE / "emb_ens-minilm-bge.npy"))
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--kernel", default="exp10")
    args = parser.parse_args()

    prompts, models, pair, pair_q, rows, emb, prompt_fold = cv_knn.load_data(args.emb)
    t0 = time.time()
    blocks = cv_knn.build_blocks(models, pair, emb, prompt_fold, kmax=args.k)
    preds = cv_knn.predict_blocks(blocks, args.k, args.kernel, "pooled")
    print(f"base predictions in {time.time()-t0:.1f}s", flush=True)
    base = cv_knn.score_rows(preds, rows)
    print("base:", json.dumps(base), flush=True)

    # s_max каждой строки (для фолбэка): из блоков top_sim[:, 0]
    smax = {}
    for (f, m), b in blocks.items():
        for i, p in enumerate(b["quer"]):
            smax[(int(p), m)] = float(b["top_sim"][i, 0])

    mq = model_quantiles_cv(rows, prompt_fold, models)
    rows_f = [(p, m, ys, prompt_fold[p]) for (p, m, ys) in rows]

    def score_with(fallback_tau: float, a_lo: float, a_hi: float) -> dict:
        tot = mae = width = 0.0
        cov = n = 0
        for (p, m, ys, f) in rows_f:
            lo, pred, hi = preds[(p, m)]
            if fallback_tau > 0 and smax[(p, m)] < fallback_tau:
                lo, pred, hi = mq[f][m]
            lo, hi = pred - a_lo * (pred - lo), pred + a_hi * (hi - pred)
            u = ys - pred
            mae += float(np.mean(np.abs(u)))
            tot += float(np.mean(np.abs(u) + 2 * np.maximum(0.1 * (ys - lo), 0.9 * (lo - ys))
                                 + 2 * np.maximum(0.9 * (ys - hi), 0.1 * (hi - ys))))
            cov += float(np.mean((ys >= lo) & (ys <= hi)))
            width += hi - lo
            n += 1
        return {"score": tot / n, "mae": mae / n, "coverage": cov / n, "width": width / n,
                "tau": fallback_tau, "a_lo": a_lo, "a_hi": a_hi}

    # распределение s_max
    sm = np.array(list(smax.values()))
    print("s_max quantiles:", {q: round(float(np.quantile(sm, q)), 3)
                               for q in (0.01, 0.05, 0.1, 0.25, 0.5)}, flush=True)

    results = []
    for tau in (0.0, 0.25, 0.30, 0.35, 0.40, 0.45):
        for a_lo, a_hi in ((1.0, 1.0), (0.9, 0.95), (0.9, 0.9), (0.85, 0.95)):
            r = score_with(tau, a_lo, a_hi)
            results.append(r)
            print(json.dumps(r), flush=True)
    results.sort(key=lambda r: r["score"])
    print("\nTOP-5:", flush=True)
    for r in results[:5]:
        print(json.dumps(r), flush=True)
    (HERE / ("extras_result_%s.json" % Path(args.emb).stem)).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
