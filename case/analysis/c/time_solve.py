"""Локальный замер времени solve.py кандидата на реальных батчах train-0007 и train-0000.

Имитирует окружение контейнера: 4 потока, ARENA_MODELS_DIR на локальные модели.
Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/c/time_solve.py --candidate cases/ar09/ways/c1-knn-minilm
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BATCHES = Path("/home/egor/arena-ar09-c1/train/dataset.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--batch-ids", default="train-0007,train-0000")
    args = parser.parse_args()

    wanted = args.batch_ids.split(",")
    found = {}
    with BATCHES.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["id"] in wanted:
                found[rec["id"]] = rec
                if len(found) == len(wanted):
                    break

    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               RAYON_NUM_THREADS="4", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               ARENA_MODELS_DIR=os.path.expanduser("~/arena-ar09-c1-analysis/models"))

    for bid in wanted:
        rec = found[bid]
        rows = json.loads(rec["input"])["rows"]
        task = json.dumps({"input": rec["input"], "assets_dir": "/assets"})
        t0 = time.time()
        proc = subprocess.run([sys.executable, "-I", str(args.candidate / "solve.py")],
                              input=task, capture_output=True, text=True, env=env, cwd="/tmp")
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"{bid}: FAILED\n{proc.stderr[-2000:]}")
            continue
        answer = json.loads(json.loads(proc.stdout)["answer"])
        n = len(answer)
        # валидность: все строки, порядок величин
        bad = [k for k, v in answer.items()
               if not (0 <= v["lo"] <= v["pred"] <= v["hi"] <= 1e5)]
        # score этого батча по reference
        import math
        ref = json.loads(rec["reference"])["output_tokens"]
        tot = 0.0
        for rid, ys in ref.items():
            p = answer[rid]
            lp, llo, lhi = math.log1p(p["pred"]), math.log1p(p["lo"]), math.log1p(p["hi"])
            row = 0.0
            for y in ys:
                ly = math.log1p(y)
                row += abs(ly - lp) + 2 * max(0.1 * (ly - llo), 0.9 * (llo - ly)) \
                    + 2 * max(0.9 * (ly - lhi), 0.1 * (lhi - ly))
            tot += row / len(ys)
        print(json.dumps({"batch": bid, "rows": len(rows), "answered": n, "bad": len(bad),
                          "batch_score": round(tot / n, 4), "seconds": round(dt, 1)}))


if __name__ == "__main__":
    main()
