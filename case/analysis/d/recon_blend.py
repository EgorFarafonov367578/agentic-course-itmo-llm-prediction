"""Разведка D: блендинг kNN-OOF (c4) с LGB-OOF (b5/b3) и λ-калибровка гибрида.

Механизм: kNN (семантика соседей) и LGB (признаки+LSA) дают нес correlated ошибки
(MAE 0.488 vs 0.500, разные источники сигнала); линейная смесь троек в log1p может
снизить и MAE, и pinball-часть. Поверх смеси — та же честная src×bucket λ.

Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/d/recon_blend.py
"""
from __future__ import annotations

import json
import pickle

import numpy as np
from common_d import B_AN, HERE, load_cache, score_triples
from recon_lambda import MIN_CELL, N_BUCKETS, fit_side, make_flat


def apply_src_bucket_lambda(oof: np.ndarray, folds: np.ndarray, probas: np.ndarray,
                            true_s: np.ndarray, flat: dict, sources: list[str]) -> np.ndarray:
    """Честная покфолдная λ-калибровка «источник × терциль pred» (машина b5)."""
    cal = oof.copy()
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
        bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), N_BUCKETS), np.nan)
            for s in range(len(sources)):
                for b in range(N_BUCKETS):
                    g = tr[(true_s[tr] == s) & (bucket_of[tr] == b)]
                    if len(g) >= MIN_CELL:
                        tab[s, b] = fit_side(oof, flat, g, side)
            for s in range(len(sources)):
                ok = ~np.isnan(tab[s])
                if ok.any() and not ok.all():
                    tab[s] = np.where(ok, tab[s], float(np.mean(tab[s][ok])))
            nans = np.isnan(tab[:, 0])
            if nans.any():
                tab[nans] = np.nanmean(tab, axis=0)
            tabs[side] = tab
        bucket_te = bucket_of[te]
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket_te]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket_te]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
    return cal


def main() -> None:
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)

    with (B_AN / "train_cache.pkl").open("rb") as fh:
        b_rows = pickle.load(fh)
    assert [r["id"] for r in b_rows] == [r["id"] for r in rows], "порядок строк B и C расходится"
    assert [r["fold"] for r in b_rows] == [r["fold"] for r in rows], "фолды B и C расходятся"

    knn = np.load(HERE / "oof_knn_c4.npy")
    out = {}
    for name, path in (("b5", B_AN / "oof_b5.npy"), ("b3", B_AN / "oof_final.npy")):
        lgb_oof = np.load(path)
        table = []
        for w in np.round(np.arange(0.0, 1.01, 0.05), 2):
            tri = w * knn + (1.0 - w) * lgb_oof
            tri.sort(axis=1)
            raw = score_triples(tri, rows)
            cal = apply_src_bucket_lambda(tri, folds, probas, true_s, flat, sources)
            cal_fm = score_triples(cal, rows)
            table.append({"w_knn": float(w), "raw": round(raw["score"], 5),
                          "raw_mae": round(raw["mae"], 5), "cal": round(cal_fm["score"], 5),
                          "cal_cov": round(cal_fm["coverage"], 3),
                          "cal_width": round(cal_fm["width"], 3)})
            print(name, json.dumps(table[-1]), flush=True)
        best = min(table, key=lambda r: r["cal"])
        out[name] = {"grid": table, "best": best}
        print(f"BEST {name}: {json.dumps(best)}", flush=True)
    (HERE / "recon_blend.json").write_text(json.dumps(out, indent=2))
    print("saved recon_blend.json")


if __name__ == "__main__":
    main()
