"""Пересчёт артефактов b1: квантили 0.1/0.5/0.9 по каждой модели + глобальный запасной вариант.

Метрика усредняет pinball по ответам строки, поэтому оптимальная константа группы —
взвешенный квантиль всех записанных длин с весом 1/k у каждого из k ответов строки.
Квантили считаются в log1p и переводятся в токены (expm1); ответ требует lo <= pred <= hi,
порядок квантилей это гарантирует. Пишет params.json рядом с собой; solve.py читает только его.

harness-venv/bin/python cases/ar09/ways/b1-modelquantiles/fit.py \
    --train /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUANTILES = (0.1, 0.5, 0.9)


def weighted_quantile(items: list[tuple[float, float]], q: float) -> float:
    """Взвешенный квантиль с линейной интерполяцией по кумулятивным весам.

    items — пары (значение, вес); интерполированное значение лежит между соседними
    порядковыми статистиками, то есть в множестве оптимумов pinball для выборки.
    """
    ordered = sorted(items)
    total = math.fsum(w for _, w in ordered)
    target = q * total
    cumulative = 0.0
    previous = ordered[0][0]
    for value, weight in ordered:
        before = cumulative
        cumulative += weight
        if cumulative >= target:
            if before < cumulative:
                frac = (target - before) / (cumulative - before)
                return previous + frac * (value - previous)
            return value
        previous = value
    return ordered[-1][0]


def table(rows: list[dict]) -> dict[str, list[float]]:
    """Квантили в токенах по значению ключа 'model': key -> [pred, lo, hi]."""
    buckets: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        bucket = buckets.setdefault(row["model"], [])
        weight = 1.0 / len(row["output_tokens"])
        for value in row["output_tokens"]:
            bucket.append((math.log1p(value), weight))
    result = {}
    for key, bucket in buckets.items():
        quantiles = [weighted_quantile(bucket, q) for q in QUANTILES]
        lo, pred, hi = (math.expm1(v) for v in quantiles)
        result[key] = [pred, lo, hi]
    return result


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(
                {
                    "model": record["input"]["model"],
                    "output_tokens": record["reference"]["output_tokens"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    arguments = parser.parse_args()
    rows = load(arguments.train)
    models = table(rows)
    every = table([{"model": "*", "output_tokens": r["output_tokens"]} for r in rows])
    params = {
        "source": str(arguments.train),
        "rows": len(rows),
        "models": models,
        "global": every["*"],
    }
    (HERE / "params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"models": len(models), "rows": len(rows)}))


if __name__ == "__main__":
    main()
