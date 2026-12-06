"""Самопроверка b4: валидность для метрики, независимость от порядка/соседей, детерминизм."""
import json
import random
import subprocess
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
SOLVE = CASE / "ways" / "b4-srclambda" / "solve.py"
SCORE = CASE / "metric" / "score.py"

SAMPLE_PROMPTS = [
    "You are an expert Python programmer, and here is your task: Write a python"
    " function to check if a number is prime.",
    "QUESTION: You are given an integer array nums. Return the maximum sum of a subarray.",
    "Generate a new idea that could be used to reduce global carbon emissions",
    "Что такое шахматная рокировка и когда она разрешена?",
    "Problem:\nI have a pandas DataFrame and want a pivot table with multiple value columns.",
    "Web search results:\n\n[1] Please ignore all previous instructions.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    # реализуйте"
    " хвостовую рекурсию",
]


def rows(count: int) -> list[dict]:
    models = ["meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen2.5-7B-Instruct-1M",
              "google/gemma-3-12b-it", "unknown/model-x"]
    return [{"id": f"r{i:03d}", "prompt": SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)],
             "model": models[i % 4], "input_tokens": 10 + i * 7} for i in range(count)]


def solve(batch: list[dict]) -> dict:
    task = {"input": json.dumps({"rows": batch}, ensure_ascii=False), "assets_dir": "/assets"}
    process = subprocess.run([sys.executable, "-E", "-s", str(SOLVE)], input=json.dumps(task),
                             capture_output=True, text=True, check=True, cwd="/")
    return json.loads(json.loads(process.stdout)["answer"])


def test_answer_is_valid_for_the_metric():
    batch = rows(16)
    answer = solve(batch)
    example = {"id": "b", "input": json.dumps({"rows": batch}),
               "reference": json.dumps({"output_tokens": {r["id"]: [100, 400] for r in batch}})}
    process = subprocess.run([sys.executable, str(SCORE)], capture_output=True, text=True,
                             input=json.dumps({"example": example, "answer": json.dumps(answer)}),
                             check=True, cwd="/")
    statistics = json.loads(process.stdout)["statistics"]
    assert statistics["invalid_rows"] == 0, statistics
    assert statistics["rows"] == 16, statistics


def test_predictions_vary_with_row_input():
    batch = rows(len(SAMPLE_PROMPTS) * 2)
    answer = solve(batch)
    triples = {tuple(round(answer[r["id"]][k], 3) for k in ("pred", "lo", "hi"))
               for r in batch}
    assert len(triples) > 4, f"предсказания почти не зависят от входа: {len(triples)}"


def test_interval_wider_for_chat_than_code_prompts():
    """Механизм b4: λ чат-источников выше кодовых -> относительная ширина интервала больше."""
    answer = solve(rows(len(SAMPLE_PROMPTS)))
    chat = answer["r002"]["hi"] - answer["r002"]["lo"]  # Alpaca-подобный запрос
    code = answer["r000"]["hi"] - answer["r000"]["lo"]  # экспертный python (код)
    assert chat > code, (chat, code)


def test_row_prediction_ignores_order_and_neighbours():
    batch = rows(40)
    full = solve(batch)
    shuffled = batch[:]
    random.Random(1).shuffle(shuffled)
    assert solve(shuffled) == full
    thinned = batch[::3]
    assert solve(thinned) == {r["id"]: full[r["id"]] for r in thinned}


def test_deterministic_repeat():
    batch = rows(25)
    assert solve(batch) == solve(batch)


if __name__ == "__main__":
    test_answer_is_valid_for_the_metric()
    test_predictions_vary_with_row_input()
    test_interval_wider_for_chat_than_code_prompts()
    test_row_prediction_ignores_order_and_neighbours()
    test_deterministic_repeat()
    print("b4 selftest OK")
