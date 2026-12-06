"""Compare honest interval-calibration schemes on a stored OOF triple matrix.

All tables are fitted per fold on the training folds only and applied to the
held-out fold, exactly like the campaign's lambda rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

LAM = np.round(np.arange(0.6, 2.001, 0.1), 3)
ADD = np.round(np.arange(-0.4, 0.401, 0.05), 3)
MIN_CELL = 300


def _fit_cell(oof, g, side, data, mode):
    boundary_col, q, q2 = (0, 0.1, 0.9) if side == "lo" else (2, 0.9, 0.1)
    pred, bound = oof[g, 1], oof[g, boundary_col]
    row_flat, y_flat, w_flat = data["row_flat"], data["y_flat"], data["w_flat"]
    mask = np.isin(row_flat, g)
    local = np.searchsorted(g, row_flat[mask])
    y, w = y_flat[mask], w_flat[mask]
    lams = [1.0] if mode == "add" else LAM
    adds = [0.0] if mode == "lam" else ADD
    best, best_val = (1.0, 0.0), None
    for lam in lams:
        base = (pred + lam * (bound - pred)) if side == "hi" else (pred - lam * (pred - bound))
        for add in adds:
            v = base + (add if side == "hi" else -add)
            u = y - v[local]
            val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
            if best_val is None or val < best_val:
                best, best_val = (float(lam), float(add)), val
    return best


def _tables(oof, data, rows, nb, mode, tr_mask):
    true_s = data["true_s"]
    n_src = int(true_s.max()) + 1
    edges = np.quantile(oof[tr_mask, 1], np.linspace(1 / nb, 1 - 1 / nb, nb - 1))
    bucket = np.searchsorted(edges, oof[:, 1], side="right")
    out = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, nb, 2), np.nan)
        for s in range(n_src):
            for b in range(nb):
                idx = np.where(tr_mask & (true_s == s) & (bucket == b))[0]
                if len(idx) >= MIN_CELL:
                    tab[s, b] = _fit_cell(oof, idx, side, data, mode)
            ok = ~np.isnan(tab[s, :, 0])
            if ok.any() and not ok.all():
                tab[s][~ok] = np.nanmean(tab[s][ok], axis=0)
        na = np.isnan(tab[:, 0, 0])
        if na.any():
            tab[na] = np.nanmean(tab, axis=0)
        out[side] = tab
    return out, bucket


def run(oof, data, rows, nb=3, mode="aff", label=""):
    folds = data["folds"]
    cal = oof.copy()
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tabs, bucket = _tables(oof, data, rows, nb, mode, folds != fold)
        lam_lo, add_lo = tabs["lo"][data["true_s"][te], bucket[te]].T
        lam_hi, add_hi = tabs["hi"][data["true_s"][te], bucket[te]].T
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0]) - add_lo
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1]) + add_hi
    res = common.score_triples(cal, rows)
    print(f"{label:10s} nb={nb} mode={mode:4s} score={res['score']:.6f} "
          f"mae={res['mae']:.6f} cov={res['coverage']:.4f} width={res['width']:.4f}",
          flush=True)
    return res


if __name__ == "__main__":
    d = common.load()
    data, rows = d["data"], d["rows"]
    for path in sys.argv[1:]:
        oof = np.load(path)
        raw = common.score_triples(oof, rows)
        print(f"\n== {Path(path).stem} raw score={raw['score']:.6f} mae={raw['mae']:.6f} "
              f"cov={raw['coverage']:.4f} width={raw['width']:.4f}", flush=True)
        for nb, mode in ((3, "lam"), (3, "add"), (3, "aff"), (5, "aff"), (7, "aff")):
            run(oof, data, rows, nb=nb, mode=mode, label=Path(path).stem[:10])
