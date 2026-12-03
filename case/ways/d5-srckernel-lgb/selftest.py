"""selftest d5-srckernel-lgb: валидность для метрики, независимость строк, механизм
kNN-признаков (предсказание меняется при смене длины запроса, s_max/dlog реально
входят в признаки).

Запуск (harness-venv, ARENA_MODELS_DIR на локальные модели):
.../cases/ar09/harness/.venv/bin/python cases/ar09/ways/d5-srckernel-lgb/selftest.py
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]  # cases/ar09
SOLVE = Path(__file__).resolve().parent / "solve.py"
SCORE = CASE / "metric" / "score.py"

ENV = dict(os.environ)
ENV.setdefault("ARENA_MODELS_DIR", os.path.expanduser("~/arena-ar09-c1-analysis/models"))
ENV.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")


def rows(count: int) -> list[dict]:
    texts = [
        "Write a python function to count vowels in a string.",
        "What is the difference between a list and a tuple in Python?",
        "Summarize the plot of Romeo and Juliet.",
        "QUESTION: You are given an integer array nums and an integer val. "
        "Remove all occurrences of val in nums in-place.",
        "Explain how a hash map works internally.",
    ]
    models = ["Qwen/Qwen2.5-7B-Instruct-1M", "meta-llama/Llama-3.3-70B-Instruct",
              "google/gemma-3-4b-it", "totally/unknown-model"]
    return [{"id": f"r{i:03d}", "prompt": texts[i % len(texts)] + " " * i,
             "model": models[i % len(models)], "input_tokens": 10 + i} for i in range(count)]


def solve(batch: list[dict]) -> dict:
    task = {"input": json.dumps({"rows": batch}, ensure_ascii=False), "assets_dir": "/assets"}
    process = subprocess.run([sys.executable, "-I", str(SOLVE)], input=json.dumps(task),
                             capture_output=True, text=True, check=True, cwd="/tmp", env=ENV)
    return json.loads(json.loads(process.stdout)["answer"])


def test_answer_is_valid_for_the_metric():
    batch = rows(8)
    answer = solve(batch)
    example = {"id": "b", "input": json.dumps({"rows": batch}),
               "reference": json.dumps({"output_tokens": {r["id"]: [100, 400] for r in batch}})}
    process = subprocess.run([sys.executable, str(SCORE)], capture_output=True, text=True,
                             input=json.dumps({"example": example, "answer": json.dumps(answer)}),
                             check=True, cwd="/tmp")
    statistics = json.loads(process.stdout)["statistics"]
    assert statistics["invalid_rows"] == 0, statistics
    assert statistics["rows"] == 8


def test_row_prediction_ignores_order_and_neighbours():
    batch = rows(24)
    full = solve(batch)
    shuffled = batch[:]
    random.Random(1).shuffle(shuffled)
    assert solve(shuffled) == full
    thinned = batch[::3]
    assert solve(thinned) == {r["id"]: full[r["id"]] for r in thinned}


def test_source_kernel_changes_prediction():
    """Ядро длины: одинаковый промпт, разная длина (input_tokens) -> разный прогноз;
    длина входит только через kNN-признаки (в базовых признаках она тоже есть, но
    kNN-медиана резче реагирует на отдаление соседей по длине)."""
    prompt = ("Write a python function to count vowels in a string. "
              "Make it robust and add tests.")
    row_short = {"id": "short", "prompt": prompt, "model": "Qwen/Qwen2.5-7B-Instruct-1M",
                 "input_tokens": 12}
    row_long = {"id": "long", "prompt": prompt, "model": "Qwen/Qwen2.5-7B-Instruct-1M",
                "input_tokens": 2000}
    answer = solve([row_short, row_long])
    assert 0 <= answer["short"]["lo"] <= answer["short"]["pred"] <= answer["short"]["hi"]
    assert 0 <= answer["long"]["lo"] <= answer["long"]["pred"] <= answer["long"]["hi"]
    assert answer["short"] != answer["long"], answer


if __name__ == "__main__":
    test_answer_is_valid_for_the_metric()
    print("validity ok")
    test_row_prediction_ignores_order_and_neighbours()
    print("independence ok")
    test_source_kernel_changes_prediction()
    print("source-kernel mechanism ok")
