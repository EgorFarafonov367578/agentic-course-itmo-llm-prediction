"""Признаки строки (prompt, model, input_tokens) для табличных моделей направления B.

Чистый stdlib: одинаковый код в fit и solve. Никакого meta: источник выводится из текста
отдельным классификатором, его вероятности добавляются снаружи.
"""
from __future__ import annotations

import math
import re

WORD = re.compile(r"[A-Za-z0-9]+")
NONASCII = re.compile(r"[^\x00-\x7f]")
PREFIXES = (
    "question:",
    "you are an expert python",
    "problem:",
    "import ",
    "web search results:",
    "<h",
    "human:",
)
CODE_TOKENS = (
    "```", "def ", "import ", "class ", "return ", "print(", "for ", "if ", "lambda",
    "self.", "==", "!=", "<=", ">=", "->", "{", "}", "[", "]", ";", "=", "<", ">",
    "()", "null", "None", "true", "false", "df.", "np.", "torch.", "plt.",
)


def _log1p(x: float) -> float:
    return math.log1p(max(0.0, float(x)))


def row_features(prompt: str, model: str, input_tokens: float) -> dict[str, float]:
    n = len(prompt)
    lower = prompt.lower()
    words = WORD.findall(prompt)
    n_words = len(words)
    avg_word = (sum(len(w) for w in words) / n_words) if n_words else 0.0
    nonascii = len(NONASCII.findall(prompt))
    digits = sum(c.isdigit() for c in prompt)
    upper = sum(c.isupper() for c in prompt)
    letters = sum(c.isalpha() for c in prompt)
    lines = prompt.split("\n")
    n_lines = len(lines)
    max_line = max((len(l) for l in lines), default=0)
    features = {
        "input_tokens_log": _log1p(input_tokens),
        "chars_log": _log1p(n),
        "words_log": _log1p(n_words),
        "avg_word_len": avg_word,
        "newlines_log": _log1p(n_lines - 1),
        "tabs_log": _log1p(prompt.count("\t")),
        "spaces_log": _log1p(prompt.count(" ")),
        "nonascii_log": _log1p(nonascii),
        "nonascii_share": nonascii / n if n else 0.0,
        "digits_log": _log1p(digits),
        "digit_share": digits / n if n else 0.0,
        "upper_share": upper / letters if letters else 0.0,
        "lines_per_char": n_lines / n if n else 0.0,
        "words_per_line": n_words / n_lines,
        "max_line_log": _log1p(max_line),
        "chars_per_token": n / input_tokens if input_tokens else 0.0,
        "ends_question": 1.0 if prompt.rstrip().endswith("?") else 0.0,
        "has_input_section": 1.0 if "\ninput:" in lower or lower.startswith("input:") else 0.0,
        "markdown_headers_log": _log1p(lower.count("\n#")),
        "bullets_log": _log1p(lower.count("\n- ") + lower.count("\n* ")),
        "numbered_log": _log1p(lower.count("\n1.")),
        "quotes_log": _log1p(prompt.count('"')),
        "distinct_word_ratio": (len({w.lower() for w in words}) / n_words) if n_words else 0.0,
    }
    for i, prefix in enumerate(PREFIXES):
        features[f"prefix_{i}"] = 1.0 if lower.startswith(prefix) else 0.0
    for j, token in enumerate(CODE_TOKENS):
        safe = re.sub(r"[^A-Za-z0-9_]", lambda m: f"x{ord(m.group()):02x}", token.strip()[:8])
        features[f"code{j}_{safe}"] = _log1p(lower.count(token))
    features["model"] = model
    return features


FEATURE_NAMES = None  # вычисляется при первом построении матрицы (без 'model')


def feature_names_static() -> list[str]:
    probe = row_features("x", "m", 1)
    return [k for k in probe if k != "model"]
