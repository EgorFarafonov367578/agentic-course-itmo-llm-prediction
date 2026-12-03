"""Калибровка интервалов на CV: симметричное/асимметричное масштабирование lo/hi вокруг pred.

lo' = pred − a_lo·(pred − lo), hi' = pred + a_hi·(hi − pred) в log1p-шкале; порядок lo'≤pred≤hi'
сохраняется. Перебор a_lo × a_hi на CV-предсказаниях фиксированной конфигурации kNN.

Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/c/cv_calib.py --emb ... [--k 50 --kernel exp10]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", default=str(HERE / "emb_all-MiniLM-L6-v2.npy"))
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--kernel", default="exp10")
    args = parser.parse_args()

    prompts, models, pair, pair_q, rows, emb, prompt_fold = cv_knn.load_data(args.emb)
    t0 = time.time()
    blocks = cv_knn.build_blocks(models, pair, emb, prompt_fold, kmax=args.k)
    preds = cv_knn.predict_blocks(blocks, args.k, args.kernel, "pooled")
    print(f"base predictions in {time.time()-t0:.1f}s", flush=True)
    base = cv_knn.score_rows(preds, rows)
    base.update(k=args.k, kernel=args.kernel, a_lo=1.0, a_hi=1.0)
    print(json.dumps(base), flush=True)

    results = [base]
    grid = [round(float(a), 2) for a in np.arange(0.6, 1.45, 0.05)]
    for a_lo in grid:
        for a_hi in grid:
            if a_lo == 1.0 and a_hi == 1.0:
                continue
            cpreds = {key: (pred - a_lo * (pred - lo), pred, pred + a_hi * (hi - pred))
                      for key, (lo, pred, hi) in preds.items()}
            agg = cv_knn.score_rows(cpreds, rows)
            agg.update(k=args.k, kernel=args.kernel, a_lo=a_lo, a_hi=a_hi)
            results.append(agg)
    results.sort(key=lambda r: r["score"])
    print("\nTOP-10:", flush=True)
    for r in results[:10]:
        print(json.dumps(r), flush=True)
    out = HERE / ("calib_result_%s.json" % Path(args.emb).stem)
    out.write_text(json.dumps(results, indent=1))
    print("written:", out, flush=True)


if __name__ == "__main__":
    main()
