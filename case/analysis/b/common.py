"""Общий код анализа направления B: загрузка train, фолды по семействам, CV-скорер.

Только stdlib: работает до готовности harness-venv. Все величины метрики — в шкале log1p.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

TRAIN_PATH = Path(
    "/home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl"
)
CACHE = Path(__file__).resolve().parent / "train_cache.pkl"


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def load_rows(cache: bool = True) -> list[dict]:
    """Строки train: id, model, input_tokens, prompt, outputs, source, category, family, fold."""
    if cache and CACHE.exists():
        with CACHE.open("rb") as fh:
            return pickle.load(fh)
    rows = []
    with TRAIN_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec["meta"]
            rows.append(
                {
                    "id": rec["id"],
                    "model": rec["input"]["model"],
                    "input_tokens": rec["input"]["input_tokens"],
                    "prompt": rec["input"]["prompt"],
                    "outputs": rec["reference"]["output_tokens"],
                    "source": meta["source"],
                    "category": meta["category"],
                    "family": meta["family"],
                    "fold": fold_of_family(meta["family"]),
                }
            )
    if cache:
        with CACHE.open("wb") as fh:
            pickle.dump(rows, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return rows


def pinball(u: float, q: float) -> float:
    return max(q * u, (q - 1.0) * u)


def score_rows(predictions: dict[str, tuple[float, float, float]], rows: list[dict]) -> dict:
    """Score по формуле метрики: MAE + 2*pinball(lo,0.1) + 2*pinball(hi,0.9), в log1p.

    predictions: id -> (pred, lo, hi) в токенах. Возвращает средние по строкам.
    """
    loss_sum = mae_sum = cov_sum = width_sum = 0.0
    n = 0
    for row in rows:
        pred, lo, hi = predictions[row["id"]]
        ys = [math.log1p(v) for v in row["outputs"]]
        p, a, b = math.log1p(pred), math.log1p(lo), math.log1p(hi)
        loss = 2.0 * math.fsum(
            pinball(y - p, 0.5) + pinball(y - a, 0.1) + pinball(y - b, 0.9) for y in ys
        ) / len(ys)
        mae = math.fsum(abs(y - p) for y in ys) / len(ys)
        cov = sum(a <= y <= b for y in ys) / len(ys)
        loss_sum += loss
        mae_sum += mae
        cov_sum += cov
        width_sum += b - a
        n += 1
    return {
        "score": loss_sum / n,
        "mae": mae_sum / n,
        "coverage": cov_sum / n,
        "width": width_sum / n,
        "rows": n,
    }


def group_quantile(values_weights: list[tuple[float, float]], q: float, interp: bool = True) -> float:
    """Взвешенный квантиль: values_weights — пары (значение, вес); interp — линейная
    интерполяция по кумулятивным весам, иначе ближайшая порядковая статистика."""
    items = sorted(values_weights)
    total = math.fsum(w for _, w in items)
    target = q * total
    cum = 0.0
    prev_v = items[0][0]
    for v, w in items:
        c0, cum = cum, cum + w
        if cum >= target:
            if interp and c0 < cum:
                frac = (target - c0) / (cum - c0)
                return prev_v + frac * (v - prev_v)
            return v
        prev_v = v
    return items[-1][0]


def build_group_table(rows: list[dict], key_fn, quantiles=(0.1, 0.5, 0.9), interp: bool = True):
    """Таблица квантилей в log1p: key -> (lo, pred, hi). Вес каждого ответа строки — 1/k."""
    groups: dict = {}
    for row in rows:
        key = key_fn(row)
        bucket = groups.setdefault(key, [])
        w = 1.0 / len(row["outputs"])
        for v in row["outputs"]:
            bucket.append((math.log1p(v), w))
    return {key: tuple(group_quantile(bucket, q, interp) for q in quantiles) for key, bucket in groups.items()}


def expm1_triple(triple: tuple[float, float, float]) -> tuple[float, float, float]:
    """(lo, pred, hi) в log1p -> (pred, lo, hi) в токенах — порядок полей ответа."""
    lo, pred, hi = triple
    return (math.expm1(pred), math.expm1(lo), math.expm1(hi))


def cv_group_quantiles(rows: list[dict], key_fn, interp: bool = True, fallback_key_fn=None):
    """CV по семействам: таблица квантилей на 4 фолдах, оценка на пятом.

    fallback_key_fn — более грубая группа для случая, когда в фолде обучения нет нужной
    группы (например, model×source -> model). Возвращает агрегированные метрики CV.
    """
    predictions: dict[str, tuple[float, float, float]] = {}
    for fold in range(5):
        train_rows = [r for r in rows if r["fold"] != fold]
        test_rows = [r for r in rows if r["fold"] == fold]
        table = build_group_table(train_rows, key_fn, interp=interp)
        fallback = build_group_table(train_rows, fallback_key_fn, interp=interp) if fallback_key_fn else None
        global_table = build_group_table(train_rows, lambda r: "*", interp=interp)
        for row in test_rows:
            key = key_fn(row)
            if key in table:
                triple = table[key]
            elif fallback is not None and fallback_key_fn(row) in fallback:
                triple = fallback[fallback_key_fn(row)]
            else:
                triple = global_table["*"]
            predictions[row["id"]] = expm1_triple(triple)
    return score_rows(predictions, rows)


def oracle_score(rows: list[dict], interp: bool = True) -> dict:
    """Нижняя граница: квантили собственных ответов строки (в log1p)."""
    predictions = {}
    for row in rows:
        weights = [(math.log1p(v), 1.0 / len(row["outputs"])) for v in row["outputs"]]
        predictions[row["id"]] = expm1_triple(
            tuple(group_quantile(weights, q, interp) for q in (0.1, 0.5, 0.9))
        )
    return score_rows(predictions, rows)
