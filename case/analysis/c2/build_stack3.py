"""Build the three-branch stack candidates e17, e18 and e19."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import QuantileRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar

import common

CACHE = common.CACHE
NB = 3

CONFIGS = {
    "e17-e2e4e9-stack": {
        "branches": {"e2": "lgb_emb64_svd100.npy", "e4": "e4_oof.npy",
                     "e9": "lex_oof.npy"},
        "honest": "stack_e2e4e9.npy",
        "features": {"e2": "e2-dense-text-lgb", "e4": "e4-allfeat-lgb",
                     "e9": "e9-lexknn-lgb"},
    },
    "e18-e1e4e9-stack": {
        "branches": {"e1": "lgb_rich.npy", "e4": "e4_oof.npy", "e9": "lex_oof.npy"},
        "honest": "stack_e1e4e9.npy",
        "features": {"e1": "e1-richknn-lgb", "e4": "e4-allfeat-lgb",
                     "e9": "e9-lexknn-lgb"},
    },
    "e19-e4e9knn-stack": {
        "branches": {"e4": "e4_oof.npy", "e9": "lex_oof.npy",
                     "knn": "knn_triples.npy"},
        "honest": "stack_e4e9knn.npy",
        "features": {"e4": "e4-allfeat-lgb", "e9": "e9-lexknn-lgb"},
    },
}


def simplex(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / len(w))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", choices=sorted(CONFIGS))
    args = parser.parse_args()
    config = CONFIGS[args.candidate]
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    branches = {name: np.load(CACHE / filename)
                for name, filename in config["branches"].items()}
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
    honest = np.load(CACHE / config["honest"])
    hon_raw = common.score_triples(honest, rows)
    hon_aff = cvar.run(honest, D, rows, nb=NB, mode="aff", label=args.candidate)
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
    base = json.loads((common.D5 / "params.json").read_text())
    params = {k: base[k] for k in ("models", "classes", "k", "kernel_tau", "tau_len",
                                   "src_exp", "emb_models", "emb_max_seq", "emb_prefixes",
                                   "global_quantiles_tokens")}
    for branch, directory in config["features"].items():
        source = json.loads(
            (common.ROOT / "cases/ar09/ways" / directory / "params.json").read_text())
        params[f"feature_names_{branch}"] = source.get(
            "feature_names", source.get(f"feature_names_{branch}"))
    e9p = json.loads((common.ROOT / "cases/ar09/ways/e9-lexknn-lgb/params.json").read_text())
    params.update({
        "candidate": args.candidate,
        "n_pca": e9p["n_pca"], "n_svd": e9p["n_svd"],
        "branch_order": names,
        "weights": W.tolist(), "weight_edges": edges.tolist(),
        "bucket_edges": sedges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "learned simplex weights (source x tercile) + affine source x tercile",
        "cv": {k: float(v) for k, v in hon_aff.items()},
        "raw_cv": {k: float(v) for k, v in hon_raw.items()},
        "deploy_raw": {k: float(v) for k, v in raw.items()},
        "train_rows": len(rows)})
    out = common.ROOT / "cases/ar09/ways" / args.candidate
    (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": hon_aff, "raw": hon_raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
