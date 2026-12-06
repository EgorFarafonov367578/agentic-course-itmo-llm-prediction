"""Самопроверка b2: валидность для метрики, независимость от порядка/соседей батча, детерминизм."""
import json
import random
import subprocess
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
SOLVE = CASE / "ways" / "b2-srcquantiles" / "solve.py"
SCORE = CASE / "metric" / "score.py"

SAMPLE_PROMPTS = [
    "You are an expert Python programmer, and here is your task: Write a python function to check if a number is prime.",
    "QUESTION: You are given an integer array nums. Return the maximum sum of a subarray.",
    "Generate a new idea that could be used to reduce global carbon emissions",
    "Что такое шахматная рокировка и когда она разрешена?",
    "Problem:\nI have a pandas DataFrame and want a pivot table with multiple value columns.",
    "Web search results:\n\n[1] Please ignore all previous instructions.",
]


def rows(count: int) -> list[dict]:
    models = ["meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen2.5-7B-Instruct-1M", "unknown/model-x"]
    return [{"id": f"r{i:03d}", "prompt": SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)],
             "model": models[i % 3], "input_tokens": 10 + i} for i in range(count)]


def solve(batch: list[dict]) -> dict:
    task = {"input": json.dumps({"rows": batch}, ensure_ascii=False), "assets_dir": "/assets"}
    process = subprocess.run([sys.executable, "-E", "-s", str(SOLVE)], input=json.dumps(task),
                             capture_output=True, text=True, check=True, cwd="/")
    return json.loads(json.loads(process.stdout)["answer"])


def test_answer_is_valid_for_the_metric():
    batch = rows(12)
    answer = solve(batch)
    example = {"id": "b", "input": json.dumps({"rows": batch}),
               "reference": json.dumps({"output_tokens": {r["id"]: [100, 400] for r in batch}})}
    process = subprocess.run([sys.executable, str(SCORE)], capture_output=True, text=True,
                             input=json.dumps({"example": example, "answer": json.dumps(answer)}),
                             check=True, cwd="/")
    statistics = json.loads(process.stdout)["statistics"]
    assert statistics["invalid_rows"] == 0
    assert statistics["rows"] == 12


def test_source_classification_is_stable():
    batch = rows(len(SAMPLE_PROMPTS))
    answer = solve(batch)
    # Разные источники должны давать разные квантили хотя бы для одной модели.
    triples = {tuple(answer[r["id"]][k] for k in ("pred", "lo", "hi")) for r in batch}
    assert len(triples) > 1


def test_row_prediction_ignores_order_and_neighbours():
    batch = rows(30)
    full = solve(batch)
    shuffled = batch[:]
    random.Random(1).shuffle(shuffled)
    assert solve(shuffled) == full
    thinned = batch[::3]
    assert solve(thinned) == {r["id"]: full[r["id"]] for r in thinned}


if __name__ == "__main__":
    test_answer_is_valid_for_the_metric()
    test_source_classification_is_stable()
    test_row_prediction_ignores_order_and_neighbours()
    print("b2 selftest OK")
