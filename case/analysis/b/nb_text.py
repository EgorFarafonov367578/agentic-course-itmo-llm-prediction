"""Мультиномиальный NB-классификатор источника по тексту запроса (чистый stdlib).

Один и тот же код используется в разведке и в кандидате b2: tokenization/train/predict.
Модель — словарь: priors по классам, счётчики признаков по классам, словарь признаков.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP_PREFIXES = ("__B__",)


def tokenize(text: str, bigrams: bool = True) -> list[str]:
    words = _TOKEN.findall(text.lower())
    if not bigrams:
        return words
    out = ["__B__ " + words[0]] if words else []
    out.extend(words)
    out.extend(f"{a} {b}" for a, b in zip(words, words[1:]))
    return out


def train_nb(docs: list[tuple[str, str]], min_df: int = 3, max_features: int = 120000,
             alpha: float = 0.5) -> dict:
    """docs: (text, class). Полный Бернулли NB: присутствие и отсутствие признаков.

    score(cls) = log_prior(cls) + const(cls) + sum_{feat in doc ∩ V} logodds(feat, cls),
    const(cls) = sum_{feat in V} log(1 - p(feat|cls)), logodds = log p - log(1-p).
    """
    df = Counter()
    class_docs = Counter()
    for text, cls in docs:
        class_docs[cls] += 1
        for feat in set(tokenize(text)):
            df[feat] += 1
    vocab = {f for f, n in df.items() if n >= min_df}
    if len(vocab) > max_features:
        vocab = set(sorted(vocab, key=lambda f: -df[f])[:max_features])
    counts: dict[str, Counter] = {cls: Counter() for cls in class_docs}
    for text, cls in docs:
        feats = {f for f in tokenize(text) if f in vocab}
        counts[cls].update(feats)
    classes = sorted(class_docs)
    log_prior = {cls: math.log(class_docs[cls] / len(docs)) for cls in classes}
    logodds: dict[str, list[float]] = {}
    const = {cls: 0.0 for cls in classes}
    for feat in vocab:
        rates = []
        for cls in classes:
            p = (counts[cls][feat] + alpha) / (class_docs[cls] + 2.0 * alpha)
            odds = math.log(p) - math.log1p(-p)
            rates.append(odds)
            const[cls] += math.log1p(-p)
        logodds[feat] = rates
    return {
        "classes": classes,
        "log_prior": log_prior,
        "const": const,
        "logodds": logodds,
        "vocab": vocab,
    }


def score_docs(model: dict, text: str) -> dict[str, float]:
    """Полный Бернулли-скор классов: prior + const + сумма logodds присутствующих признаков."""
    classes = model["classes"]
    scores = {cls: model["log_prior"][cls] + model["const"][cls] for cls in classes}
    logodds = model["logodds"]
    for feat in set(tokenize(text)):
        rates = logodds.get(feat)
        if rates is not None:
            for cls, r in zip(classes, rates):
                scores[cls] += r
    return scores


def predict(model: dict, text: str) -> str:
    scores = score_docs(model, text)
    return max(scores, key=scores.get)
