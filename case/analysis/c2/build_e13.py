"""Build e13-lite-stack: e5's learned stack without the e2 branch (e1, e4, knn)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import QuantileRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common

OUT = common.ROOT / "cases/ar09/ways/e13-lite-stack"
CACHE = common.CACHE
NB = 3


def simplex(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / len(w))


def main() -> None:
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    branches = {"e1": np.load(CACHE / "lgb_rich.npy"),
                "e4": np.load(CACHE / "e4_oof.npy"),
                "knn": np.load(CACHE / "knn_triples.npy")}
    names = list(branches)
    preds = np.stack([branches[b][:, 1] for b in names], 1)
    y_row = np.asarray([np.mean(np.log1p(r["outputs"])) for r in rows])
    true_s = D["true_s"]
    n_src = len(meta["sources"])
    edges = np.quantile(preds.mean(1), np.linspace(1 / NB, 1 - 1 / NB, NB - 1))
    bucket = np.searchsorted(edges, preds.mean(1), side="right")
    W = np.full((n_src, NB, len(names)), 1.0 / len(names))
    for s in range(n_src):
        for b in range(NB):
            g = np.where((true_s == s) & (bucket == b))[0]
            if len(g) >= 200:
                qr = QuantileRegressor(quantile=0.5, alpha=0.0, fit_intercept=False,
                                       solver="highs")
                qr.fit(preds[g], y_row[g])
                W[s, b] = simplex(qr.coef_)
    print("weights mean", W.mean((0, 1)).round(3), flush=True)
    stack = np.stack([branches[b] for b in names], 1)
    honest = np.load(CACHE / "stack_oof.npy")
    hon_raw = common.score_triples(honest, rows)
    hon_aff = cvar.run(honest, D, rows, nb=NB, mode="aff", label="e13-honest")
    blend = np.sum(W[true_s, bucket][:, :, None] * stack, 1)
    raw = common.score_triples(blend, rows)
    sedges = np.quantile(blend[:, 1], np.linspace(1 / NB, 1 - 1 / NB, NB - 1))
    sbucket = np.searchsorted(sedges, blend[:, 1], side="right")
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, NB, 2), np.nan)
        for s in range(n_src):
            for b in range(NB):
                g = np.where((true_s == s) & (sbucket == b))[0]
                if len(g) >= cvar.MIN_CELL:
                    tab[s, b] = cvar._fit_cell(blend, g, side, D, "aff")
            ok = ~np.isnan(tab[s, :, 0])
            if ok.any() and not ok.all():
                tab[s][~ok] = np.nanmean(tab[s][ok], axis=0)
        na = np.isnan(tab[:, 0, 0])
        if na.any():
            tab[na] = np.nanmean(tab, axis=0)
        tabs[side] = tab
    e5p = json.loads((common.ROOT / "cases/ar09/ways/e5-stack-affi/params.json").read_text())
    base = json.loads((common.D5 / "params.json").read_text())
    params = {k: base[k] for k in ("models", "classes", "k", "kernel_tau", "tau_len",
                                   "src_exp", "emb_models", "emb_max_seq", "emb_prefixes",
                                   "global_quantiles_tokens")}
    params.update({
        "candidate": "e13-lite-stack",
        "branch_order": names,
        "branch_features": {"e1": e5p["branch_features"]["e1"],
                            "e4": e5p["branch_features"]["e4"]},
        "n_pca": e5p["n_pca"], "n_svd": e5p["n_svd"],
        "weights": W.tolist(), "weight_edges": edges.tolist(),
        "bucket_edges": sedges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "affine source x pred-tercile on the three-branch blend",
        "cv": {k: float(v) for k, v in hon_aff.items()},
        "raw_cv": {k: float(v) for k, v in hon_raw.items()},
        "deploy_raw": {k: float(v) for k, v in raw.items()},
        "train_rows": len(rows)})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": hon_aff, "raw": hon_raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
