from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

GRID = np.round(np.arange(0.6, 2.01, 0.05), 3)
N_BUCKETS, MIN_CELL = 3, 300


def _fit_side(oof, g, side, data):
    boundary_col, q, q2 = (0, 0.1, 0.9) if side == "lo" else (2, 0.9, 0.1)
    pred, boundary = oof[g, 1], oof[g, boundary_col]
    row_flat, y_flat, w_flat = data["row_flat"], data["y_flat"], data["w_flat"]
    mask = np.isin(row_flat, g)
    local = np.searchsorted(g, row_flat[mask])
    y, w = y_flat[mask], w_flat[mask]
    best, best_val = None, None
    for cand in GRID:
        v = (pred + cand * (boundary - pred) if side == "hi"
             else pred - cand * (pred - boundary))
        u = y - v[local]
        val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
        if best_val is None or val < best_val:
            best, best_val = float(cand), val
    return best


def honest(oof: np.ndarray, data: dict, rows: list[dict], *, buckets=True, d_meta=None) -> tuple[np.ndarray, dict]:
    folds, probas, true_s = data["folds"], data["probas"], data["true_s"]
    sources = d_meta["sources"]
    cal = oof.copy()
    per_fold = {}
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        if buckets:
            edges = np.quantile(oof[tr, 1], np.linspace(1/3, 2/3, 2))
            bucket = np.searchsorted(edges, oof[:, 1], side="right")
        else:
            edges, bucket = None, np.zeros(len(rows), dtype=np.int64)
        nb = N_BUCKETS if buckets else 1
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), nb), np.nan)
            for s in range(len(sources)):
                for b in range(nb):
                    g = tr[(true_s[tr] == s) & (bucket[tr] == b)]
                    if len(g) < MIN_CELL:
                        continue
                    tab[s, b] = _fit_side(oof, g, side, data)
            for s in range(len(sources)):
                ok = ~np.isnan(tab[s])
                if ok.any() and not ok.all():
                    tab[s] = np.where(ok, tab[s], np.mean(tab[s][ok]))
            nans = np.isnan(tab[:, 0])
            if nans.any():
                tab[nans] = np.nanmean(tab, axis=0)
            tabs[side] = tab
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket[te]]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket[te]]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
        fm = common.score_triples(cal[te], [rows[i] for i in te])
        per_fold[fold] = {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in fm.items()}
    return cal, {"edges": None if edges is None else edges.tolist(), "folds": per_fold}


def evaluate(oof: np.ndarray, *, buckets=True, out: Path | None = None) -> dict:
    d = common.load(); data, rows = d["data"], d["rows"]
    raw = common.score_triples(oof, rows)
    cal, info = honest(oof, data, rows, buckets=buckets, d_meta=d["meta"])
    fm = common.score_triples(cal, rows)
    result = {"raw": {k: float(v) for k, v in raw.items()},
              "calibrated": {k: float(v) for k, v in fm.items()},
              "calibration": info}
    if out is not None:
        np.save(out, cal)
        out.with_suffix(".json").write_text(json.dumps(result, indent=2, default=float))
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    oof = np.load(path)
    print(json.dumps(evaluate(oof, out=path.with_suffix(".cal.npy")), indent=2, default=float))
