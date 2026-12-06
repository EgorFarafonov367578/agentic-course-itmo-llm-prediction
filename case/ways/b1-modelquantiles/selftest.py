"""Самопроверка b1 по образцу cases/ar09/tests/test_baseline.py: валидность для метрики
и независимость предсказания строки от порядка и состава батча."""
import json
import random
import subprocess
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
SOLVE = CASE / "ways" / "b1-modelquantiles" / "solve.py"
SCORE = CASE / "metric" / "score.py"


def rows(count: int) -> list[dict]:
    models = ["meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen2.5-7B-Instruct-1M", "unknown/model-x"]
    return [{"id": f"r{i:03d}", "prompt": f"текст {i} " * (i % 7), "model": models[i % 3],
             "input_tokens": 10 + i} for i in range(count)]


def solve(batch: list[dict]) -> dict:
    task = {"input": json.dumps({"rows": batch}, ensure_ascii=False), "assets_dir": "/assets"}
    process = subprocess.run([sys.executable, "-E", "-s", str(SOLVE)], input=json.dumps(task),
                             capture_output=True, text=True, check=True, cwd="/")
    return json.loads(json.loads(process.stdout)["answer"])


def test_answer_is_valid_for_the_metric():
    batch = rows(9)
    answer = solve(batch)
    example = {"id": "b", "input": json.dumps({"rows": batch}),
               "reference": json.dumps({"output_tokens": {r["id"]: [100, 400] for r in batch}})}
    process = subprocess.run([sys.executable, str(SCORE)], capture_output=True, text=True,
                             input=json.dumps({"example": example, "answer": json.dumps(answer)}),
                             check=True, cwd="/")
    statistics = json.loads(process.stdout)["statistics"]
    assert statistics["invalid_rows"] == 0
    assert statistics["rows"] == 9


def test_prediction_depends_on_model_only():
    batch = rows(6)
    answer = solve(batch)
    by_model = {}
    for row in batch:
        triple = answer[row["id"]]
        by_model.setdefault(row["model"], set()).add((triple["pred"], triple["lo"], triple["hi"]))
    assert all(len(v) == 1 for v in by_model.values())


def test_row_prediction_ignores_order_and_neighbours():
    batch = rows(20)
    full = solve(batch)
    shuffled = batch[:]
    random.Random(1).shuffle(shuffled)
    assert solve(shuffled) == full
    thinned = batch[::3]
    assert solve(thinned) == {r["id"]: full[r["id"]] for r in thinned}


if __name__ == "__main__":
    test_answer_is_valid_for_the_metric()
    test_prediction_depends_on_model_only()
    test_row_prediction_ignores_order_and_neighbours()
    print("b1 selftest OK")
