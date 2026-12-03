"""Разведка b2: точность NB-классификатора источника (family-CV) и score модели×предсказанный источник."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_group_table, expm1_triple, load_rows, score_rows  # noqa: E402
from nb_text import predict, train_nb  # noqa: E402

ROWS = load_rows()
PROMPTS = {r["id"]: r["prompt"] for r in ROWS}
t0 = time.time()

# Уникальные промпты (id prompt_id нет под рукой в кэше; семья уже держит повторы вместе,
# для обучения NB дубликаты 13 моделей одного запроса просто перевешивают — обучаем на строках).
confusion = defaultdict(Counter)
pred_source = {}
for fold in range(5):
    train_docs = [(r["prompt"], r["source"]) for r in ROWS if r["fold"] != fold]
    model = train_nb(train_docs, min_df=3, max_features=120000)
    for r in ROWS:
        if r["fold"] == fold:
            pred_source[r["id"]] = predict(model, r["prompt"])
    print(f"fold {fold} trained, {time.time() - t0:.0f}s", flush=True)

correct = sum(1 for r in ROWS if pred_source[r["id"]] == r["source"])
print(f"source NB accuracy = {correct / len(ROWS):.4f}")
for src in sorted({r["source"] for r in ROWS}):
    sub = [r for r in ROWS if r["source"] == src]
    acc = sum(pred_source[r["id"]] == src for r in sub) / len(sub)
    top_wrong = Counter(pred_source[r["id"]] for r in sub if pred_source[r["id"]] != src).most_common(3)
    print(f"  {src:15s} n={len(sub):6d} acc={acc:.4f} wrong->{top_wrong}")

# Downstream: таблица квантилей по (модель, предсказанный источник), CV по тем же фолдам.
predictions = {}
for fold in range(5):
    train_rows = [r for r in ROWS if r["fold"] != fold]
    test_rows = [r for r in ROWS if r["fold"] == fold]
    true_key = lambda r: (r["model"], r["source"])  # noqa: E731
    pred_key = lambda r: (r["model"], pred_source[r["id"]])  # noqa: E731
    table_true = build_group_table(train_rows, true_key)
    table_pred = build_group_table(train_rows, pred_key)
    model_table = build_group_table(train_rows, lambda r: r["model"])
    global_table = build_group_table(train_rows, lambda r: "*")
    for r in test_rows:
        key = (r["model"], pred_source[r["id"]])
        triple = table_pred.get(key) or model_table.get(r["model"]) or global_table["*"]
        predictions[r["id"]] = expm1_triple(triple)
    # контроль с истинным источником на этом фолде
metrics = score_rows(predictions, ROWS)
print(f"model x predicted-source score={metrics['score']:.4f} mae={metrics['mae']:.4f} "
      f"cov={metrics['coverage']:.3f} width={metrics['width']:.3f}")

out = {"accuracy": correct / len(ROWS), "downstream": metrics}
Path(__file__).resolve().parent.joinpath("recon_source_nb.json").write_text(
    json.dumps(out, indent=2) + "\n")
print("saved", "recon_source_nb.json", f"{time.time() - t0:.0f}s total")
