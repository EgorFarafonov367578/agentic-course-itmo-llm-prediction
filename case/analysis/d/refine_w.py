"""Уточнение веса смеси w для d4 (OOF 2-way kNN-признаки в LGB) на сохранённых OOF.

recon_knnfeat2 показал минимум на левом краю сетки (w=0.30, cal 0.89870);
проверяем 0.05–0.40 с шагом 0.025 + per-quantile раскладку эффекта. λ честная
покфолдная, машина как в d3/d4. Лёгкий numpy-процесс.

Запуск: .../.venv/bin/python cases/ar09/analysis/d/refine_w.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_d import B_AN, HERE, load_cache, score_triples  # noqa: E402
from recon_knnfeat2 import src_bucket_lambda  # noqa: E402
from recon_lambda import make_flat  # noqa: E402

W_GRID = np.round(np.arange(0.05, 0.425, 0.025), 4)


def main() -> None:
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)
    feats = np.load(HERE / "oof_knn_feats_2way.npy")
    knn = feats[:, :3].copy()
    lgb = np.load(HERE / "oof_lgb_knnfeat_2way.npy")

    out = []
    for w in W_GRID:
        tri = w * knn + (1.0 - w) * lgb
        tri.sort(axis=1)
        raw = score_triples(tri, rows)
        cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
        fm = score_triples(cal, rows)
        out.append({"w_knn": float(w), "raw": round(raw["score"], 5),
                    "raw_mae": round(raw["mae"], 5), "cal": round(fm["score"], 5),
                    "cal_mae": round(fm["mae"], 5), "cov": round(fm["coverage"], 3),
                    "width": round(fm["width"], 3)})
        print(json.dumps(out[-1]), flush=True)
    best = min(out, key=lambda r: r["cal"])
    print("BEST", json.dumps(best))
    (HERE / "refine_w_d4.json").write_text(json.dumps({"grid": out, "best": best}, indent=2))
    print("saved refine_w_d4.json")


if __name__ == "__main__":
    main()
