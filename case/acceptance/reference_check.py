"""Проверка метрики на открытом train через опорные предсказатели, без runner и журнала.

Каждый батч оценивается score.py отдельным процессом, как в оценщике, затем aggregate.py.
Предсказатели: baseline (params.json), оракул по собственным ответам строки (нижняя граница,
использует эталон и решением не является) и пустой ответ (ожидается ровно штраф 40).
Завершается ошибкой, если у baseline или оракула есть невалидные строки, пустой ответ получил не
ровно 40 на всех строках или оракул не лучше baseline.

uv run python cases/ar09/acceptance/reference_check.py \
    --batches cases/ar09/dataset/data/castillo.train.batched.jsonl
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parents[1]
METRIC = CASE / "metric"
PARAMS = json.loads((CASE / "ways" / "baseline" / "params.json").read_text())


def own_quantile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def baseline(batch: dict) -> str:
    rows = json.loads(batch["input"])["rows"]
    return json.dumps({r["id"]: {name: PARAMS[name] for name in ("pred", "lo", "hi")}
                       for r in rows})


def oracle(batch: dict) -> str:
    outputs = json.loads(batch["reference"])["output_tokens"]
    return json.dumps({key: {"pred": own_quantile(v, 0.5), "lo": own_quantile(v, 0.1),
                             "hi": own_quantile(v, 0.9)} for key, v in outputs.items()})


def run(script: str, payload: dict) -> dict:
    process = subprocess.run([sys.executable, str(METRIC / script)], input=json.dumps(payload),
                             capture_output=True, text=True, check=True, cwd="/")
    return json.loads(process.stdout)


def measure(batches: list[dict], predictor) -> dict:
    results = []
    for batch in batches:
        answer = predictor(batch)
        statistics = run("score.py", {"example": batch, "answer": answer})["statistics"]
        results.append({"example_id": batch["id"], "answer": answer, "statistics": statistics})
    total = {name: math.fsum(r["statistics"][name] for r in results)
             for name in ("rows", "valid_rows", "mae_sum", "coverage_sum", "width_sum")}
    valid = total["valid_rows"]
    return {
        "score": run("aggregate.py", {"results": results})["score"],
        "rows": int(total["rows"]),
        "invalid_rows": int(total["rows"] - valid),
        "mae": total["mae_sum"] / valid if valid else None,
        "coverage": total["coverage_sum"] / valid if valid else None,
        "width": total["width_sum"] / valid if valid else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.batches.open(encoding="utf-8") as source:
        batches = [json.loads(line) for line in source if line.strip()]
    report = {name: measure(batches, predictor) for name, predictor in (
        ("baseline", baseline), ("oracle", oracle), ("empty", lambda batch: ""),
    )}
    constant, best, empty = report["baseline"], report["oracle"], report["empty"]
    checks = {
        "valid_answers": constant["invalid_rows"] == best["invalid_rows"] == 0,
        "empty_is_penalty": empty["score"] == 40.0 and empty["invalid_rows"] == empty["rows"],
        "oracle_beats_baseline": best["score"] < constant["score"]
        and best["mae"] < constant["mae"],
    }
    print(json.dumps({"batches": len(batches), **report, "checks": checks,
                      "passed": all(checks.values())}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
