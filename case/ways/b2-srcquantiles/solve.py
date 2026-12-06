"""b2-srcquantiles: классификация источника по тексту запроса + квантили (модель × источник).

Протокол немодельного runner: stdin — {"input": "<JSON батча>", ...}, stdout —
{"answer": "<JSON {id: {pred, lo, hi}}>"} (токены). Предсказание строки зависит только от её входа.

Классификатор — TF-IDF (уни+биграммы, sublinear tf, L2) + softmax-регрессия, экспортированные
из fit.py в чистые массивы (source_lr.json); рантайм зависит только от stdlib. Квантили
0.1/0.5/0.9 — из quantiles.json по паре (модель, классифицированный источник), с fallback
на модель и глобальные квантили.
"""
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "source_lr.json").read_text())
QUANTILES = json.loads((HERE / "quantiles.json").read_text())

TOKEN = re.compile(r"(?u)\b\w\w+\b")
VOCAB_INDEX = {ngram: i for i, ngram in enumerate(PARAMS["vocab"])}
IDF = PARAMS["idf"]
CLASSES = PARAMS["classes"]
COEF = PARAMS["coef"]
INTERCEPT = PARAMS["intercept"]


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tfidf_scores(prompt: str) -> dict[int, float]:
    """Индексы словаря -> значение TF-IDF (sublinear tf, idf из модели), до L2-нормировки."""
    tokens = TOKEN.findall(strip_accents(prompt.lower()))
    counts: dict[int, int] = {}
    for token in tokens:
        index = VOCAB_INDEX.get(token)
        if index is not None:
            counts[index] = counts.get(index, 0) + 1
    for a, b in zip(tokens, tokens[1:]):
        ngram = VOCAB_INDEX.get(a + " " + b)
        if ngram is not None:
            counts[ngram] = counts.get(ngram, 0) + 1
    scores = {i: (1.0 + math.log(c)) * IDF[i] for i, c in counts.items()}
    norm = math.sqrt(math.fsum(v * v for v in scores.values()))
    if norm > 0.0:
        scores = {i: v / norm for i, v in scores.items()}
    return scores


def classify(prompt: str) -> str:
    scores = tfidf_scores(prompt)
    best_class, best_score = None, None
    for k, cls in enumerate(CLASSES):
        decision = INTERCEPT[k] + math.fsum(
            value * COEF[k][i] for i, value in scores.items()
        )
        if best_score is None or decision > best_score:
            best_class, best_score = cls, decision
    return best_class


def predict(row: dict) -> dict:
    source = classify(row["prompt"])
    triple = QUANTILES["model_source"].get(
        f"{row['model']}\t{source}"
    ) or QUANTILES["model"].get(row["model"]) or QUANTILES["global"]
    pred, lo, hi = triple
    return {"pred": pred, "lo": lo, "hi": hi}


def main() -> None:
    rows = json.loads(json.load(sys.stdin)["input"])["rows"]
    answer = {row["id"]: predict(row) for row in rows}
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
