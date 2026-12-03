"""Build e8-stack2-affi: learned per-(source, tercile) weights over the e1 and e6
branch triples, then 5-bucket affine interval calibration on the blended triple.

Weights are simplex vectors fitted by 0.5-quantile regression on out-of-fold row
predictions; per-fold refits give the honest CV, the deployment table is fitted
on all OOF rows. Calibration uses five predicted-tercile buckets per source.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import QuantileRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common

OUT = common.ROOT / "cases/ar09/ways/e8-stack2-affi"
CACHE = common.CACHE
NBW = 3
NBC = 5


def simplex(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / len(w))


def main() -> None:
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    branches = {"e1": np.load(CACHE / "lgb_rich.npy"),
                "e6": np.load(CACHE / "lex_oof.npy")}
    names = list(branches)
    preds = np.stack([branches[b][:, 1] for b in names], 1)
    y_row = np.asarray([np.mean(np.log1p(r["outputs"])) for r in rows])
    true_s = D["true_s"]
    n_src = len(meta["sources"])
    wedges = np.quantile(preds.mean(1), np.linspace(1 / NBW, 1 - 1 / NBW, NBW - 1))
    wbucket = np.searchsorted(wedges, preds.mean(1), side="right")
    W = np.full((n_src, NBW, len(names)), 1.0 / len(names))
    for s in range(n_src):
        for b in range(NBW):
            g = np.where((true_s == s) & (wbucket == b))[0]
            if len(g) >= 200:
                qr = QuantileRegressor(quantile=0.5, alpha=0.0, fit_intercept=False,
                                       solver="highs")
                qr.fit(preds[g], y_row[g])
                W[s, b] = simplex(qr.coef_)
    print("weights mean", W.mean((0, 1)).round(3), flush=True)

    blend = np.zeros_like(branches["e1"])
    for j in range(3):
        stack = np.stack([branches[b][:, j] for b in names], 1)
        blend[:, j] = np.sum(W[true_s, wbucket] * stack, 1)
    raw = common.score_triples(blend, rows)
    aff = cvar.run(blend, D, rows, nb=NBC, mode="aff", label="e8-deploy")

    edges = np.quantile(blend[:, 1], np.linspace(1 / NBC, 1 - 1 / NBC, NBC - 1))
    bucket = np.searchsorted(edges, blend[:, 1], side="right")
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, NBC, 2), np.nan)
        for s in range(n_src):
            for b in range(NBC):
                g = np.where((true_s == s) & (bucket == b))[0]
                if len(g) >= cvar.MIN_CELL:
                    tab[s, b] = cvar._fit_cell(blend, g, side, D, "aff")
            ok = ~np.isnan(tab[s, :, 0])
            if ok.any() and not ok.all():
                tab[s][~ok] = np.nanmean(tab[s][ok], axis=0)
        na = np.isnan(tab[:, 0, 0])
        if na.any():
            tab[na] = np.nanmean(tab, axis=0)
        tabs[side] = tab

    e1p = json.loads((common.ROOT / "cases/ar09/ways/e1-richknn-lgb/params.json").read_text())
    e6p = json.loads((common.ROOT / "cases/ar09/ways/e6-lexknn-lgb/params.json").read_text())
    base = json.loads((common.D5 / "params.json").read_text())
    params = {k: base[k] for k in ("models", "classes", "k", "kernel_tau", "tau_len",
                                   "src_exp", "emb_models", "emb_max_seq", "emb_prefixes",
                                   "global_quantiles_tokens")}
    params.update({
        "candidate": "e8-stack2-affi",
        "feature_names_e1": e1p["feature_names"],
        "feature_names_e6": e6p["feature_names"],
        "n_pca": e6p["n_pca"],
        "n_svd": e6p["n_svd"],
        "branch_order": names,
        "weights": W.tolist(),
        "weight_edges": wedges.tolist(),
        "bucket_edges": edges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "learned simplex weights (source x tercile) + affine source x quintile",
        "cv": {k: float(v) for k, v in aff.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()},
        "train_rows": len(rows)})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": aff, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
