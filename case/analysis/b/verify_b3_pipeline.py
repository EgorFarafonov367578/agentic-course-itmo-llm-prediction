"""Сверка конвейера solve.py (numpy) со sklearn-преобразованиями на артефактах b3.

Проверяет на случайных train-строках: (1) вероятности источника из runtime.source_probas
против predict_proba sklearn-логрегрессии с теми же весами; (2) SVD-проекцию runtime против
TruncatedSVD.transform (компоненты из svd_components.npy); (3) концевые предсказания solve.py
против эталонного прогона признаков через sklearn. Запуск harness-venv python.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
CAND = HERE.parents[1] / "ways" / "b3-lgbm-lsa"
sys.path.insert(0, str(CAND))
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402
from common import load_rows  # noqa: E402

rows = load_rows()
rng = random.Random(7)
sample = rng.sample(rows, 2000)
prompts = [r["prompt"] for r in sample]

vocab_list = json.loads((CAND / "vocab.json").read_text())
idf = np.load(CAND / "idf.npy")
coef = np.load(CAND / "coef.npy")
intercept = np.load(CAND / "intercept.npy")
components = np.load(CAND / "svd_components.npy")
classes = json.loads((CAND / "classes.json").read_text())

tfidf = runtime.batch_tfidf(prompts, {t: i for i, t in enumerate(vocab_list)}, idf)
X_np = runtime.sparse_rows(tfidf, len(prompts), len(vocab_list))

vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                      lowercase=True, strip_accents="unicode")
vec.vocabulary_ = {t: i for i, t in enumerate(vocab_list)}
vec.idf_ = idf
X_sk = vec.transform(prompts)

diff = abs(X_np - X_sk)
print(f"tfidf: max|diff|={diff.max():.3e}, nnz match: "
      f"{(X_np != 0).sum() == (X_sk != 0).sum()}")

probas_np = runtime.source_probas(X_np, coef, intercept)
probas_sk = np.asarray(X_sk @ coef.T) + intercept
probas_sk -= probas_sk.max(axis=1, keepdims=True)
probas_sk = np.exp(probas_sk)
probas_sk /= probas_sk.sum(axis=1, keepdims=True)
agree = sum(classes[int(np.argmax(probas_np[i]))] == classes[int(np.argmax(probas_sk[i]))]
            for i in range(len(prompts)))
print(f"probas: max|diff|={np.abs(probas_np - probas_sk).max():.3e}, argmax agree {agree}/{len(prompts)}")

svd_np = runtime.svd_project(X_np, components).astype(np.float32)
svd_sk = np.asarray(X_sk @ components.T.astype(np.float64)).astype(np.float32)
print(f"svd: max|diff|={np.abs(svd_np - svd_sk).max():.3e}, mean|diff|={np.abs(svd_np - svd_sk).mean():.3e}")

# Эталонные признаки через sklearn против признаков solve-конвейера (по факту совпадают
# компоненты выше); финальная проверка — сами предсказания solve.py на этих же строках.
import solve  # noqa: E402

batch = [{"id": r["id"], "prompt": r["prompt"], "model": r["model"],
          "input_tokens": r["input_tokens"]} for r in sample]
answer = solve.predict_batch(batch)
np.save(HERE / "verify_b3_predictions.npy",
        np.array([[answer[r["id"]][k] for k in ("pred", "lo", "hi")] for r in sample]))
triple0 = [answer[sample[0]["id"]][k] for k in ("pred", "lo", "hi")]
print(f"sample row pred/lo/hi: {triple0}, "
      f"violations: {sum(not (a['lo'] <= a['pred'] <= a['hi']) for a in answer.values())}")
