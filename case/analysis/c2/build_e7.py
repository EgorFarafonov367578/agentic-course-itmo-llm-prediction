"""Build e7-blende1e6-affi: equal-weight blend of two complementary LightGBM triples.

e1 emphasises 26 rich semantic-kNN descriptors; e6 adds a lexical TF-IDF/SVD
neighbour view on top of semantic kNN and dense text blocks. A fixed 0.5/0.5
blend of their triples is calibrated affinely per source x predicted-tercile
cell. Weight vector is fixed (no learned stacking), tables are fitted per fold
for the honest CV and on all OOF rows for deployment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common

OUT = common.ROOT / "cases/ar09/ways/e7-blende1e6-affi"
CACHE = common.CACHE
NB = 3
W_E1 = 0.5


def main() -> None:
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    e1 = np.load(CACHE / "lgb_rich.npy")
    e6 = np.load(CACHE / "lex_oof.npy")
    blend = W_E1 * e1 + (1 - W_E1) * e6
    raw = common.score_triples(blend, rows)
    aff = cvar.run(blend, D, rows, nb=NB, mode="aff", label="e7-deploy")

    true_s = D["true_s"]
    n_src = len(meta["sources"])
    edges = np.quantile(blend[:, 1], np.linspace(1 / NB, 1 - 1 / NB, NB - 1))
    bucket = np.searchsorted(edges, blend[:, 1], side="right")
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, NB, 2), np.nan)
        for s in range(n_src):
            for b in range(NB):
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
        "candidate": "e7-blende1e6-affi",
        "feature_names_e1": e1p["feature_names"],
        "feature_names_e6": e6p["feature_names"],
        "n_pca": e6p["n_pca"],
        "n_svd": e6p["n_svd"],
        "blend_weights": {"e1": W_E1, "e6": 1 - W_E1},
        "bucket_edges": edges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "affine source x pred-tercile on the 0.5/0.5 e1+e6 blend",
        "cv": {k: float(v) for k, v in aff.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()},
        "train_rows": len(rows)})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": aff, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
