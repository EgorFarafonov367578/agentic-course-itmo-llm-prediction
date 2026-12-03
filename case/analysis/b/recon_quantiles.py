"""Разведка: CV-оценка квантильных таблиц по разным группировкам (stdlib).

Схема CV фиксирована доской: fold = sha256('ar09-c1-cv:'+family)[:8] % 5.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_group_table, cv_group_quantiles, load_rows, score_rows  # noqa: E402

ROWS = load_rows()
print(f"rows={len(ROWS)} folds={[sum(1 for r in ROWS if r['fold'] == f) for f in range(5)]}")

SCHEMES = {
    "global": (lambda r: "*", None),
    "model": (lambda r: r["model"], None),
    "source": (lambda r: r["source"], None),
    "model_x_source": (lambda r: (r["model"], r["source"]), lambda r: r["model"]),
    "model_x_src_x_cat": (lambda r: (r["model"], r["source"], r["category"]), lambda r: (r["model"], r["source"])),
}

results = {}
for name, (key_fn, fallback_fn) in SCHEMES.items():
    metrics = cv_group_quantiles(ROWS, key_fn, interp=True, fallback_key_fn=fallback_fn)
    results[name] = metrics
    print(f"{name:18s} score={metrics['score']:.4f} mae={metrics['mae']:.4f} "
          f"cov={metrics['coverage']:.3f} width={metrics['width']:.3f}", flush=True)

# Интерполяция vs порядковая статистика на model_x_source
metrics_ord = cv_group_quantiles(ROWS, SCHEMES["model_x_source"][0], interp=False,
                                 fallback_key_fn=SCHEMES["model_x_source"][1])
print(f"model_x_source (order-stat) score={metrics_ord['score']:.4f} mae={metrics_ord['mae']:.4f} "
      f"cov={metrics_ord['coverage']:.3f} width={metrics_ord['width']:.3f}")

# Оракул: квантили собственных ответов строки (нижняя граница любого предсказателя)
from common import oracle_score  # noqa: E402
oracle = oracle_score(ROWS)
print(f"oracle row score={oracle['score']:.4f} mae={oracle['mae']:.4f} "
      f"cov={oracle['coverage']:.3f} width={oracle['width']:.3f}")

out = Path(__file__).resolve().parent / "recon_quantiles.json"
out.write_text(json.dumps({"cv": results, "oracle": oracle, "order_stat": metrics_ord}, indent=2) + "\n")
print("saved", out)
