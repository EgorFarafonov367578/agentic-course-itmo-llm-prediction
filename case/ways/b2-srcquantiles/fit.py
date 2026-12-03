"""Пересчёт артефактов b2 из train-данных: классификатор источника + квантильные таблицы.

Обучение на train разрешено условиями кейса (мета источника открыт только на train; на решении
доступен лишь вход строки, поэтому источник выводится классификатором из текста запроса).

1) TF-IDF (уни+биграммы, sublinear tf, min_df=3, max_features=300k) + L2-логрегрессия
   (C=10) предсказывают источник по 7 классам; модель экспортируется в чистые массивы
   source_lr.json (vocab, idf, classes, coef, intercept) — solve.py считает её без sklearn.
2) Взвешенные квантили 0.1/0.5/0.9 в log1p по (модель × источник), модель и глобальные —
   в quantiles.json (pred, lo, hi в токенах).

harness-venv/bin/python cases/ar09/ways/b2-srcquantiles/fit.py \
    --train /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl
"""
import argparse
import json
import math
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
QUANTILE_LEVELS = (0.1, 0.5, 0.9)


def weighted_quantile(items: list[tuple[float, float]], q: float) -> float:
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


def group_triples(rows: list[dict], key_fn) -> dict[str, list[float]]:
    buckets: dict = {}
    for row in rows:
        buckets.setdefault(key_fn(row), []).append(row)
    tables = {}
    for key, group in buckets.items():
        items = []
        for row in group:
            weight = 1.0 / len(row["output_tokens"])
            items.extend((math.log1p(v), weight) for v in row["output_tokens"])
        quantiles = [weighted_quantile(items, q) for q in QUANTILE_LEVELS]
        lo, pred, hi = (math.expm1(v) for v in quantiles)
        tables[key] = [pred, lo, hi]
    return tables


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    arguments = parser.parse_args()
    rows = []
    with arguments.train.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(
                {
                    "model": record["input"]["model"],
                    "prompt": record["input"]["prompt"],
                    "source": record["meta"]["source"],
                    "output_tokens": record["reference"]["output_tokens"],
                }
            )
    prompts = [r["prompt"] for r in rows]
    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3,
                                 max_features=300000, lowercase=True, strip_accents="unicode")
    features = vectorizer.fit_transform(prompts)
    classifier = LogisticRegression(C=10.0, max_iter=2000)
    classifier.fit(features, [r["source"] for r in rows])
    in_sample = classifier.score(features, [r["source"] for r in rows])
    # Порядок coef: строки = классы classifier.classes_; столбцы = индексы признаков
    # vocabulary_ (колонка матрицы), idf_ выровнен по тем же индексам. Выписываем n-граммы
    # по возрастанию индекса колонки.
    index_to_ngram = {index: ngram for ngram, index in vectorizer.vocabulary_.items()}
    ordered_vocab = [index_to_ngram[i] for i in range(len(index_to_ngram))]
    export = {
        "source_train_file": str(arguments.train),
        "rows": len(rows),
        "in_sample_accuracy": in_sample,
        "classes": list(classifier.classes_),
        "vocab": ordered_vocab,
        "idf": [float(v) for v in vectorizer.idf_],
        "coef": [[float(v) for v in row] for row in classifier.coef_],
        "intercept": [float(v) for v in classifier.intercept_],
    }
    (HERE / "source_lr.json").write_text(json.dumps(export))
    print(f"classifier: classes={len(export['classes'])} vocab={len(export['vocab'])} "
          f"in_sample_accuracy={in_sample:.4f}")
    quantiles = {
        "source_train_file": str(arguments.train),
        "model_source": group_triples(rows, lambda r: f"{r['model']}\t{r['source']}"),
        "model": group_triples(rows, lambda r: r["model"]),
        "global": group_triples(rows, lambda r: "*")["*"],
    }
    (HERE / "quantiles.json").write_text(json.dumps(quantiles, sort_keys=True))
    print(f"quantiles: model_source={len(quantiles['model_source'])} model={len(quantiles['model'])}")


if __name__ == "__main__":
    main()
