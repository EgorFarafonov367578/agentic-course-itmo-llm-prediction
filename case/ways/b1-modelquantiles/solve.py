"""b1-modelquantiles: взвешенные квантили 0.1/0.5/0.9 длины ответа по модели (13 групп).

Протокол немодельного runner: stdin — {"input": "<JSON батча>", ...}, stdout —
{"answer": "<JSON {id: {pred, lo, hi}}>"} (токены). Предсказание строки зависит только от её входа;
неизвестная модель откатывается к глобальным квантилам из params.json.
"""
import json
import sys
from pathlib import Path

PARAMS = json.loads((Path(__file__).resolve().parent / "params.json").read_text())


def predict(row: dict) -> dict:
    pred, lo, hi = PARAMS["models"].get(row["model"], PARAMS["global"])
    return {"pred": pred, "lo": lo, "hi": hi}


def main() -> None:
    rows = json.loads(json.load(sys.stdin)["input"])["rows"]
    answer = {row["id"]: predict(row) for row in rows}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
