"""Проба 7: λ по источнику (soft) × терцилю предсказанной длины (honest CV).

Гипотеза: условная дисперсия меняется и с длиной ответа, не только с источником;
границы терцилей берутся из OOF-pred чужих фолдов, λ — по (источник × терциль),
применяется мягкой смесью по источнику внутри терциля строки. Запуск harness-venv python.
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
TRUE_S = np.array([CLASSES.index(r["source"]) for r in ROWS], dtype=np.int64)
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)
N_S, N_B = len(CLASSES), 3


def fit_side(tr_rows: np.ndarray, bucket_of: np.ndarray, side: str) -> np.ndarray:
    """λ[(s, b)] по строкам tr_rows; bucket_of — терциль строки (по чужим OOF)."""
    boundary_col = 0 if side == "lo" else 2
    q = 0.1 if side == "lo" else 0.9
    q2 = 0.9 if side == "lo" else 0.1
    lams = np.full((N_S, N_B), np.nan)
    for s in range(N_S):
        for b in range(N_B):
            g = tr_rows[(TRUE_S[tr_rows] == s) & (bucket_of[tr_rows] == b)]
            if len(g) < 300:  # мало данных — фолд в общую λ источника (подберем вторым проходом)
                continue
            inv = np.full(len(ROWS), -1, dtype=np.int64)
            inv[g] = np.arange(len(g))
            mask = np.isin(ROW_OF, g)
            local = inv[ROW_OF[mask]]
            y, w = Y[mask], W[mask]
            pred = OOF[g, 1]
            boundary = OOF[g, boundary_col]
            best_lam, best_val = None, None
            for cand in GRID:
                v = pred + cand * (boundary - pred)
                val = float(np.sum(w * np.maximum(q * (y - v[local]), -q2 * (y - v[local]))))
                if best_val is None or val < best_val:
                    best_lam, best_val = float(cand), val
            lams[s, b] = best_lam
    return lams


predictions = {}
for fold in range(5):
    te = FOLDS == fold
    tr = np.where(~te)[0]
    qs = np.quantile(OOF[tr, 1], [1 / 3, 2 / 3])
    bucket_of = np.digitize(OOF[:, 1], qs)
    lam_lo = fit_side(tr, bucket_of, "lo")
    lam_hi = fit_side(tr, bucket_of, "hi")
    # Пропуски (малые ячейки) — λ источника из среднего по доступным терцилям.
    for lams in (lam_lo, lam_hi):
        for s in range(N_S):
            ok = ~np.isnan(lams[s])
            if ok.any() and not ok.all():
                lams[s] = np.where(ok, lams[s], float(np.mean(lams[s][ok])))
        nan_s = np.isnan(lams[:, 0])
        if nan_s.any():
            lams[nan_s] = np.nanmean(lams, axis=0) if np.isfinite(np.nanmean(lams, axis=0)).all() else 1.4
    row_lo = np.einsum("is,sb->ib", PROBA, lam_lo)[np.arange(len(ROWS)), bucket_of]
    row_hi = np.einsum("is,sb->ib", PROBA, lam_hi)[np.arange(len(ROWS)), bucket_of]
    lo = OOF[:, 1] - row_lo * (OOF[:, 1] - OOF[:, 0])
    hi = OOF[:, 1] + row_hi * (OOF[:, 2] - OOF[:, 1])
    for i in np.where(te)[0]:
        predictions[ROWS[i]["id"]] = (float(np.expm1(OOF[i, 1])),
                                      float(np.expm1(lo[i])), float(np.expm1(hi[i])))

total = score_rows(predictions, ROWS)
per_fold = [score_rows({r["id"]: predictions[r["id"]] for r in ROWS if r["fold"] == f},
                       [r for r in ROWS if r["fold"] == f]) for f in range(5)]
print("src_bucket CV %.4f cov %.3f width %.3f | folds:" % (total["score"], total["coverage"],
                                                           total["width"]),
      " ".join("%.4f" % f["score"] for f in per_fold))
HERE.joinpath("probe7_lambda_bucket.json").write_text(
    json.dumps({"total": total, "per_fold": per_fold}, indent=2) + "\n")
print("saved probe7_lambda_bucket.json")
