"""Dev-проба 5: пер-источниковая λ-калибровка вместо глобальной пары (фолд 3).

Гипотеза: оптимальная ширина интервала зависит от источника (дисперсия Alpaca и
ShareGPT заметно шире кодовых); глобальная λ — компромисс. На inference источник
неизвестен, но есть вероятности LR (OOF lr_proba_all.npy для dev-строк честные),
поэтому реализуемы два варианта: (a) λ по истинному источнику — верхняя граница
(мета на решении недоступна, только для оценки резерва); (b) мягкая смесь
λ(x) = Σ_s p_s(x)·λ_s по OOF-вероятностям — реализуемо. Сравнение на dev-OOF
конфига D1/E_svd100 (probe_dev_oof_E_svd100.npy, тот же D1). Запуск harness-venv python.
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
dev_idx = [i for i, r in enumerate(ROWS) if r["fold"] == DEV_FOLD]
dev_rows = [ROWS[i] for i in dev_idx]
N = len(dev_rows)
Y = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in dev_rows])
W = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in dev_rows])
ROW_OF = np.concatenate([np.full(len(r["outputs"]), j, dtype=np.int64)
                         for j, r in enumerate(dev_rows)])
OOF = np.load(HERE / "probe_dev_oof_E_svd100.npy")
LR_PROBA = np.load(HERE / "lr_proba_all.npy")[dev_idx]
CLASSES = json.loads((HERE / "recon_source_lr.json").read_text())["classes"]
SOURCES = sorted({r["source"] for r in ROWS})
assert CLASSES == SOURCES, (CLASSES, SOURCES)
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)


def full_score(lo: np.ndarray, hi: np.ndarray) -> dict:
    """lo/hi — по dev-строкам (N); разворачиваются на ответы ROW_OF."""
    lo_e, hi_e = lo[ROW_OF], hi[ROW_OF]
    p = OOF[ROW_OF, 1]
    pin = (np.maximum(0.5 * (Y - p), -0.5 * (Y - p))
           + np.maximum(0.1 * (Y - lo_e), -0.9 * (Y - lo_e))
           + np.maximum(0.9 * (Y - hi_e), -0.1 * (Y - hi_e)))
    width = float(np.mean(hi_e - lo_e))
    cov = float(np.sum(W * ((lo_e <= Y) & (Y <= hi_e))) / N)
    return {"score": float(2.0 * np.sum(W * pin) / N), "coverage": cov, "width": width}


def optimize(side: str, groups: np.ndarray) -> np.ndarray:
    """Лучшая λ стороны side для каждой группы; groups — номер группы на dev-строку."""
    lam = np.zeros(len(set(groups.tolist())))
    for g in range(len(lam)):
        rows = np.where(groups == g)[0]
        inv = np.full(N, -1, dtype=np.int64)
        inv[rows] = np.arange(len(rows))
        mask = np.isin(ROW_OF, rows)
        local = inv[ROW_OF[mask]]
        y, w = Y[mask], W[mask]
        pred = OOF[rows, 1]
        best_lam, best_val = None, None
        for cand in GRID:
            if side == "lo":
                v = pred - cand * (pred - OOF[rows, 0])
                val = float(np.sum(w * np.maximum(0.1 * (y - v[local]), -0.9 * (y - v[local]))))
            else:
                v = pred + cand * (OOF[rows, 2] - pred)
                val = float(np.sum(w * np.maximum(0.9 * (y - v[local]), -0.1 * (y - v[local]))))
            if best_val is None or val < best_val:
                best_lam, best_val = float(cand), val
        lam[g] = best_lam
    return lam


def expand(lam_lo_rows: np.ndarray, lam_hi_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = OOF[:, 1] - lam_lo_rows * (OOF[:, 1] - OOF[:, 0])
    hi = OOF[:, 1] + lam_hi_rows * (OOF[:, 2] - OOF[:, 1])
    return lo, hi


report = {}

# (0) Глобальная пара — базовая линия этой пробы.
g_lo = np.full(N, optimize("lo", np.zeros(N, dtype=np.int64))[0])
g_hi = np.full(N, optimize("hi", np.zeros(N, dtype=np.int64))[0])
report["global"] = full_score(*expand(g_lo, g_hi))

# (a) λ по истинному источнику — верхняя граница резерва (на решении недоступна).
true_g = np.array([SOURCES.index(r["source"]) for r in dev_rows])
t_lo_lam, t_hi_lam = optimize("lo", true_g), optimize("hi", true_g)
lo, hi = expand(t_lo_lam[true_g], t_hi_lam[true_g])
report["true_source"] = {**full_score(lo, hi),
                         "lam": {SOURCES[g]: (t_lo_lam[g], t_hi_lam[g]) for g in range(7)}}

# (b) Мягкая смесь по OOF-вероятностям источника: λ(x) = Σ_s p_s(x)·λ_s — реализуемо.
mix_lo = np.full(N, 0.9)  # λ_s обучены по истинным группам, применяются смесью
mix_lo = LR_PROBA @ t_lo_lam
mix_hi = LR_PROBA @ t_hi_lam
report["soft_mix"] = full_score(*expand(mix_lo, mix_hi))

# (c) λ по argmax предсказанного источника — реализуемо, грубее смеси.
pred_g = np.argmax(LR_PROBA, axis=1)
report["argmax_source"] = full_score(*expand(t_lo_lam[pred_g], t_hi_lam[pred_g]))

for k, v in report.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
              if kk != "lam"}, flush=True)
print("true_source lambdas:", report["true_source"]["lam"])

HERE.joinpath("probe5_lambda_src.json").write_text(json.dumps(report, indent=2) + "\n")
print("saved probe5_lambda_src.json")
