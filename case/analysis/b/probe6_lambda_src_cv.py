"""Проба 6: честный family-CV пер-источниковой мягкой λ-калибровки (b4-кандидат).

Схема: λ_lo,s/λ_hi,s для каждого из 7 источников подбираются на OOF-тройках чужих
фолдов (oof_final.npy, конфиг D1/SVD100), применяются к фолду f мягкой смесью
λ(x) = Σ_s p_s(x)·λ_s по OOF-вероятностям lr_proba_all.npy (честный режим inference).
Для сравнения — глобальная λ тем же покфолдным способом (реплика cv_final 0.9917).
Запуск harness-venv python.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_rows, score_rows  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS = load_rows()
OOF = np.load(HERE / "oof_final.npy")
PROBA = np.load(HERE / "lr_proba_all.npy")
CLASSES = json.loads((HERE / "recon_source_lr.json").read_text())["classes"]
FOLDS = np.array([r["fold"] for r in ROWS])
Y = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
W = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])
ROW_OF = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                         for i, r in enumerate(ROWS)])
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)
N_S = len(CLASSES)
TRUE_S = np.array([CLASSES.index(r["source"]) if r["source"] in CLASSES else -1
                   for r in ROWS], dtype=np.int64)


def side_lambda(rows_mask: np.ndarray, side: str, per_source: bool):
    """λ по строкам rows_mask: глобальная пара или по истинному источнику train-строк."""
    if per_source:
        groups = [np.where(rows_mask & (TRUE_S == s_i))[0] for s_i in range(N_S)]
        names = list(CLASSES)
    else:
        groups = [np.where(rows_mask)[0]]
        names = ["*"]
    lams = []
    for g_rows in groups:
        inv = np.full(len(ROWS), -1, dtype=np.int64)
        inv[g_rows] = np.arange(len(g_rows))
        mask = np.isin(ROW_OF, g_rows)
        local = inv[ROW_OF[mask]]
        y, w = Y[mask], W[mask]
        pred = OOF[g_rows, 1]
        boundary = OOF[g_rows, 0] if side == "lo" else OOF[g_rows, 2]
        q = 0.1 if side == "lo" else 0.9
        q2 = 0.9 if side == "lo" else 0.1
        best_lam, best_val = None, None
        for cand in GRID:
            v = pred + cand * (boundary - pred)
            val = float(np.sum(w * np.maximum(q * (y - v[local]), -q2 * (y - v[local]))))
            if best_val is None or val < best_val:
                best_lam, best_val = float(cand), val
        lams.append(best_lam)
    return np.array(lams), names


def run(per_source: bool) -> dict:
    predictions = {}
    per_fold = {}
    for fold in range(5):
        te = FOLDS == fold
        tr = ~te
        lam_lo, _ = side_lambda(tr, "lo", per_source)
        lam_hi, _ = side_lambda(tr, "hi", per_source)
        if per_source:
            row_lo = PROBA @ lam_lo
            row_hi = PROBA @ lam_hi
        else:
            row_lo = np.full(len(ROWS), lam_lo[0])
            row_hi = np.full(len(ROWS), lam_hi[0])
        lo = OOF[:, 1] - row_lo * (OOF[:, 1] - OOF[:, 0])
        hi = OOF[:, 1] + row_hi * (OOF[:, 2] - OOF[:, 1])
        for i in np.where(te)[0]:
            predictions[ROWS[i]["id"]] = (float(np.expm1(OOF[i, 1])),
                                          float(np.expm1(lo[i])), float(np.expm1(hi[i])))
        fm = score_rows({r["id"]: predictions[r["id"]] for r in ROWS if r["fold"] == fold},
                        [r for r in ROWS if r["fold"] == fold])
        per_fold[fold] = fm
    total = score_rows(predictions, ROWS)
    return {"total": total, "per_fold": per_fold}


out = {"global": run(False), "per_source_soft": run(True)}
for k, v in out.items():
    print(k, "CV %.4f" % v["total"]["score"], "cov %.3f" % v["total"]["coverage"],
          "width %.3f" % v["total"]["width"],
          "| folds:", " ".join("%.4f" % f["score"] for f in v["per_fold"].values()))
HERE.joinpath("probe6_lambda_src_cv.json").write_text(json.dumps(out, indent=2) + "\n")
print("saved probe6_lambda_src_cv.json")
