"""Build e14-e2b-cal5: the e2b dense-text model with five-bucket affine calibration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_variants as cvar
import common

OUT = common.ROOT / "cases/ar09/ways/e14-e2b-cal5"
CACHE = common.CACHE
NB = 5


def main() -> None:
    d = common.load()
    D, rows, meta = d["data"], d["rows"], d["meta"]
    oof = np.load(CACHE / "lgb_emb64_svd100.npy")
    raw = common.score_triples(oof, rows)
    aff = cvar.run(oof, D, rows, nb=NB, mode="aff", label="e14-honest")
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
    params = json.loads((OUT / "params.json").read_text())
    params.update({
        "candidate": "e14-e2b-cal5",
        "bucket_edges": edges.tolist(),
        "lam_lo_table": tabs["lo"][:, :, 0].tolist(),
        "add_lo_table": tabs["lo"][:, :, 1].tolist(),
        "lam_hi_table": tabs["hi"][:, :, 0].tolist(),
        "add_hi_table": tabs["hi"][:, :, 1].tolist(),
        "calibration": "affine source x pred-quintile (pinball grid)",
        "cv": {k: float(v) for k, v in aff.items()},
        "raw_cv": {k: float(v) for k, v in raw.items()}})
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(json.dumps({"cv": aff, "raw": raw}, default=float), flush=True)


if __name__ == "__main__":
    main()
