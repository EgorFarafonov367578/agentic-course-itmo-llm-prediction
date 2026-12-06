"""Общий код b3-lgbm-lsa для fit.py и solve.py: признаки строки + текстовый конвейер.

Только stdlib + numpy + scipy (есть в образе runner). Текстовый конвейер точно
воспроизводит sklearn TfidfVectorizer(sublinear_tf, ngram (1,2), l2) над словарём/idf
из fit.py: lowercase -> NFKD-снятие диакритики -> (?u)\\b\\w\\w+\\b -> уни+биграммы ->
(1+ln tf)*idf -> L2. Из него: вероятности источника (softmax LR) и SVD-проекция.
"""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

WORD = re.compile(r"(?u)\b\w\w+\b")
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


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(prompt: str) -> list[str]:
    return WORD.findall(strip_accents(prompt.lower()))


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
    max_line = max((len(line) for line in lines), default=0)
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


def batch_tfidf(prompts: list[str], vocab: dict[str, int], idf: np.ndarray) -> dict:
    """TF-IDF строк батча в разреженном виде: {indices, indptr, values} (float64, L2)."""
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for prompt in prompts:
        tokens = tokenize(prompt)
        counts: dict[int, int] = {}
        for token in tokens:
            index = vocab.get(token)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        for a, b in zip(tokens, tokens[1:], strict=False):
            index = vocab.get(a + " " + b)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        items = sorted(counts)
        norm = math.sqrt(math.fsum(((1.0 + math.log(counts[i])) * idf[i]) ** 2 for i in items))
        for i in items:
            value = (1.0 + math.log(counts[i])) * idf[i]
            data.append(value / norm if norm > 0.0 else value)
            indices.append(i)
        indptr.append(len(indices))
    return {"indices": np.asarray(indices, dtype=np.int64),
            "indptr": np.asarray(indptr, dtype=np.int64),
            "values": np.asarray(data, dtype=np.float64)}


def sparse_rows(tfidf: dict, n_rows: int, n_cols: int):
    """scipy CSR по данным batch_tfidf (импорт внутри: solve-окружение содержит scipy)."""
    from scipy.sparse import csr_matrix
    return csr_matrix((tfidf["values"], tfidf["indices"], tfidf["indptr"]),
                      shape=(n_rows, n_cols))


def source_probas(X, coef: np.ndarray, intercept: np.ndarray) -> np.ndarray:
    """softmax(intercept + X @ coef.T) — predict_proba LogisticRegression (multinomial)."""
    decision = np.asarray(X @ coef.T) + intercept
    decision -= decision.max(axis=1, keepdims=True)
    exp = np.exp(decision)
    return exp / exp.sum(axis=1, keepdims=True)


def svd_project(X, components: np.ndarray) -> np.ndarray:
    """X @ components.T — TruncatedSVD.transform без центрирования."""
    return np.asarray(X @ components.T)
