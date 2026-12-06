"""Build e12-ratio-lgb: e9 features, length-normalised target, affine calibration."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common
import exp_feats

OUT = common.ROOT / "cases/ar09/ways/e12-ratio-lgb"
OOF = common.CACHE / "ratio_oof.npy"
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=17)
ROUNDS, NB = 400, 3


def main() -> None:
    class A:
        knn6 = rich = pca = svd = lex = True
        char_svd = 0
    X, names, d = exp_feats.build_matrix(A())
    D, rows, meta = d["data"], d["rows"], d["meta"]
    off = np.log1p(np.array([float(r["input_tokens"]) for r in rows]))
    y = D["y_flat"].astype(np.float64) - off[D["row_flat"]]
    w, ridx = D["w_flat"].astype(np.float64), D["row_flat"]
    dtrain = lgb.Dataset(X[ridx], label=y, weight=w, feature_name=names,
                         free_raw_data=True)
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha, "num_threads": 4}, dtrain,
                            num_boost_round=ROUNDS)
        booster.save_model(str(OUT / f"model_{['lo','pred','hi'][a]}.txt"))
        del booster
        gc.collect()
    del dtrain
    gc.collect()

    oof = np.load(OOF)
    raw = common.score_triples(oof, rows)
    aff = cvar.run(oof, D, rows, nb=NB, mode="aff", label="e12-deploy")
    edges = np.quantile(oof[:, 1], np.linspace(1 / NB, 1 - 1 / NB, NB - 1))
    bucket = np.searchsorted(edges, oof[:, 1], side="right")
    n_src = len(meta["sources"])
    tabs = {}
    for side in ("lo", "hi"):
        tab = np.full((n_src, NB, 2), np.nan)
        for s in range(n_src):
            for b in range(NB):
                g = np.where((D["true_s"] == s) & (bucket == b))[0]
                if len(g) >= cvar.MIN_CELL:
                    tab[s, b] = cvar._fit_cell(oof, g, side, D, "aff")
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
    params.update({
        "candidate": "e12-ratio-lgb", "feature_names": names,
        "target": "ratio", "bucket_edges": edges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "affine source x pred-tercile (pinball grid)",
        "lgb_params": {**PARAMS, "rounds": ROUNDS},
        "n_pca": 64, "n_svd": 100, "train_rows": len(rows),
        "cv": {k: float(v) for k, v in aff.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()}})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": aff, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
