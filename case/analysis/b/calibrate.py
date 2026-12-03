"""Калибровка ширины интервала по dev-OOF LightGBM (фолд 3, probe_dev_oof_*.npy).

Метрика штрафует узкие интервалы через pinball(0.1)/pinball(0.9): если предсказанные
квантили систематически сжаты (cov 0.65 при номинале 0.80), расширение вокруг pred
уменьшает score. Преобразование: lo' = pred - λ_lo·(pred-lo), hi' = pred + λ_hi·(hi-pred)
(в log1p). Pinball-часть lo зависит только от λ_lo, часть hi — только от λ_hi, поэтому
каждая сторона оптимизируется отдельным 1-D перебором. Варианты: глобальная пара
(λ_lo, λ_hi) и отдельная пара по каждой из 13 моделей. Печать по-стороннего покрытия
P(y<lo), P(y>hi). Запуск harness-venv python.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_rows  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS = load_rows()
DEV_FOLD = 3
dev_rows = [r for r in ROWS if r["fold"] == DEV_FOLD]
N = len(dev_rows)
Y = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in dev_rows])
W = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in dev_rows])
ROW_OF = np.concatenate([np.full(len(r["outputs"]), j, dtype=np.int64)
                         for j, r in enumerate(dev_rows)])
MODEL_OF = np.array([r["model"] for r in dev_rows])
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)


def side_coverage(triples: np.ndarray) -> tuple[float, float]:
    lo = triples[ROW_OF, 0]
    hi = triples[ROW_OF, 2]
    return float(np.sum(W * (Y < lo)) / N), float(np.sum(W * (Y > hi)) / N)


def full_score(triples: np.ndarray) -> float:
    lo, p, hi = triples[ROW_OF, 0], triples[ROW_OF, 1], triples[ROW_OF, 2]
    u_p = Y - p
    pin = (np.maximum(0.5 * u_p, -0.5 * u_p)
           + np.maximum(0.1 * (Y - lo), -0.9 * (Y - lo))
           + np.maximum(0.9 * (Y - hi), -0.1 * (Y - hi)))
    return float(2.0 * np.sum(W * pin) / N)


def optimize_side(side: str, triples: np.ndarray, row_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Лучшая λ для стороны 'lo'|'hi' по всем (или выбранным) dev-строкам.

    Возвращает (λ, минимизируемая сумма pinball*вес; нормировка общая, константна)."""
    if row_mask is None:
        rows = np.arange(N)
    else:
        rows = np.where(row_mask)[0]
    inv = np.full(N, -1, dtype=np.int64)
    inv[rows] = np.arange(len(rows))
    out_mask = np.isin(ROW_OF, rows)
    local = inv[ROW_OF[out_mask]]
    y, w = Y[out_mask], W[out_mask]
    pred = triples[rows, 1]
    best_lam, best_val = None, None
    for lam in GRID:
        if side == "lo":
            cand = pred - lam * (pred - triples[rows, 0])
            val = float(np.sum(w * np.maximum(0.1 * (y - cand[local]), -0.9 * (y - cand[local]))))
        else:
            cand = pred + lam * (triples[rows, 2] - pred)
            val = float(np.sum(w * np.maximum(0.9 * (y - cand[local]), -0.1 * (y - cand[local]))))
        if best_val is None or val < best_val:
            best_lam, best_val = float(lam), val
    return best_lam, best_val


report = {}
for path in sorted(HERE.glob("probe_dev_oof_*.npy")):
    name = path.stem.replace("probe_dev_oof_", "")
    oof = np.load(path)
    base_score = full_score(oof)
    below, above = side_coverage(oof)
    lam_lo, _ = optimize_side("lo", oof)
    lam_hi, _ = optimize_side("hi", oof)
    glob = oof.copy()
    glob[:, 0] = oof[:, 1] - lam_lo * (oof[:, 1] - oof[:, 0])
    glob[:, 2] = oof[:, 1] + lam_hi * (oof[:, 2] - oof[:, 1])
    per_model = {}
    pm = oof.copy()
    for m in sorted(set(MODEL_OF)):
        mask = MODEL_OF == m
        m_lo, _ = optimize_side("lo", oof, mask)
        m_hi, _ = optimize_side("hi", oof, mask)
        per_model[m] = {"lam_lo": m_lo, "lam_hi": m_hi, "n": int(mask.sum())}
        pm[mask, 0] = oof[mask, 1] - m_lo * (oof[mask, 1] - oof[mask, 0])
        pm[mask, 2] = oof[mask, 1] + m_hi * (oof[mask, 2] - oof[mask, 1])
    report[name] = {
        "base": {"score": base_score, "below_lo": below, "above_hi": above},
        "global": {"lam_lo": lam_lo, "lam_hi": lam_hi, "score": full_score(glob),
                   "below_lo": side_coverage(glob)[0], "above_hi": side_coverage(glob)[1]},
        "per_model": {"score": full_score(pm), "table": per_model},
    }
    r = report[name]
    print(f"{name}: base={base_score:.4f} (below {below:.3f} / above {above:.3f}) -> "
          f"global λ=({lam_lo:.2f},{lam_hi:.2f}) score={r['global']['score']:.4f} "
          f"(below {r['global']['below_lo']:.3f} / above {r['global']['above_hi']:.3f}); "
          f"per-model={r['per_model']['score']:.4f}", flush=True)

HERE.joinpath("calibrate.json").write_text(json.dumps(report, indent=2) + "\n")
print("saved calibrate.json")
