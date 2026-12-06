"""Recompute the e3-hetero-blend lambda tables and CV from the two branch OOF files."""
import sys, json, numpy as np
sys.path.insert(0, 'cases/ar09/analysis/c2')
import common, calibrate  # noqa: E402
d = common.load(); rows = d["rows"]; D = d["data"]
a = np.load('/tmp/ar09-c2-analysis/lgb_emb64_svd100.npy')
b = np.load('/tmp/ar09-c2-analysis/lgb_rich.npy')
W = 0.5
m = W*a + (1-W)*b
m.sort(axis=1)
cal, info = calibrate.honest(m, D, rows, buckets=True, d_meta=d["meta"])
raw = common.score_triples(m, rows); cv = common.score_triples(cal, rows)
print("raw", raw, "\ncal", cv)
np.save('/tmp/ar09-c2-analysis/e3_blend_oof.npy', m)
edges = np.quantile(m[:, 1], [1/3, 2/3])
bucket = np.searchsorted(edges, m[:, 1], side='right')
tabs = {}
for side in ("lo", "hi"):
    tab = np.full((len(d["meta"]["sources"]), 3), np.nan)
    for s in range(len(d["meta"]["sources"])):
        for bb in range(3):
            g = np.where((D["true_s"] == s) & (bucket == bb))[0]
            if len(g) >= calibrate.MIN_CELL:
                tab[s, bb] = calibrate._fit_side(m, g, side, D)
        ok = ~np.isnan(tab[s])
        if ok.any() and not ok.all():
            tab[s] = np.where(ok, tab[s], np.mean(tab[s][ok]))
    nans = np.isnan(tab[:, 0])
    if nans.any():
        tab[nans] = np.nanmean(tab, axis=0)
    tabs[side] = tab
out = {"w_e2": W, "w_e1": 1-W, "raw": {k: float(v) for k, v in raw.items()},
       "cv": {k: float(v) for k, v in cv.items()}, "edges": edges.tolist(),
       "lam_lo": tabs["lo"].tolist(), "lam_hi": tabs["hi"].tolist(), "folds": info["folds"]}
json.dump(out, open('/tmp/ar09-c2-analysis/e3_cal.json','w'), indent=1)
print("edges", edges, "\nfolds", info["folds"])
