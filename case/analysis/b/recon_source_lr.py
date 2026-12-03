"""Разведка b2 (sklearn): TF-IDF + LogisticRegression для источника по тексту запроса.

Сравнение с NB и оценка downstream score (модель × предсказанный источник) на family-CV.
Запуск harness-venv python'ом.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_group_table, expm1_triple, load_rows, score_rows  # noqa: E402

ROWS = load_rows()
PROMPTS = [r["prompt"] for r in ROWS]
t0 = time.time()
N_JOBS = 4

pred_source: dict[int, str] = {}
proba_all = np.zeros((len(ROWS), 7))
classes = None
for fold in range(5):
    train_idx = [i for i, r in enumerate(ROWS) if r["fold"] != fold]
    test_idx = [i for i, r in enumerate(ROWS) if r["fold"] == fold]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                          lowercase=True, strip_accents="unicode")
    X_train = vec.fit_transform([PROMPTS[i] for i in train_idx])
    X_test = vec.transform([PROMPTS[i] for i in test_idx])
    y_train = [ROWS[i]["source"] for i in train_idx]
    clf = LogisticRegression(C=10.0, max_iter=2000)
    clf.fit(X_train, y_train)
    classes = list(clf.classes_)
    proba = clf.predict_proba(X_test)
    for j, i in enumerate(test_idx):
        pred_source[i] = classes[int(np.argmax(proba[j]))]
        proba_all[i] = proba[j]
    print(f"fold {fold}: acc={np.mean([pred_source[i] == ROWS[i]['source'] for i in test_idx]):.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

acc = sum(pred_source[i] == ROWS[i]["source"] for i in range(len(ROWS))) / len(ROWS)
print(f"LR source accuracy = {acc:.4f}")
for src in sorted({r["source"] for r in ROWS}):
    idx = [i for i, r in enumerate(ROWS) if r["source"] == src]
    a = sum(pred_source[i] == src for i in idx) / len(idx)
    wrong = Counter(pred_source[i] for i in idx if pred_source[i] != src).most_common(2)
    print(f"  {src:15s} n={len(idx):6d} acc={a:.4f} wrong->{wrong}")

# Downstream: квантили по (модель, предсказанный источник), та же схема, что в кандидате
predictions = {}
for fold in range(5):
    train_rows = [r for r in ROWS if r["fold"] != fold]
    test_rows = [r for r in ROWS if r["fold"] == fold]
    table = build_group_table(train_rows, lambda r: (r["model"], r["source"]))
    model_table = build_group_table(train_rows, lambda r: r["model"])
    global_table = build_group_table(train_rows, lambda r: "*")
    pred_by_id = {id(r): pred_source[i] for i, r in enumerate(ROWS)}
    for r in test_rows:
        key = (r["model"], pred_by_id[id(r)])
        triple = table.get(key) or model_table.get(r["model"]) or global_table["*"]
        predictions[r["id"]] = expm1_triple(triple)

metrics = score_rows(predictions, ROWS)
print(f"model x LR-predicted-source score={metrics['score']:.4f} mae={metrics['mae']:.4f} "
      f"cov={metrics['coverage']:.3f} width={metrics['width']:.3f}")

np.save(Path(__file__).resolve().parent / "lr_proba_all.npy", proba_all)
Path(__file__).resolve().parent.joinpath("recon_source_lr.json").write_text(
    json.dumps({"accuracy": acc, "downstream": metrics, "classes": classes}, indent=2) + "\n")
print("saved", f"{time.time() - t0:.0f}s total")
