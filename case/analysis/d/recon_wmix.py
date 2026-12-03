"""Разведка D: per-source / per-model веса смеси kNN+LGB против глобального w.

Механизм: у kNN и LGB разные профили ошибок по источникам (kNN силён на чатовых
повторяющихся промптах, LGB-LSA на кодовых) и по моделям (плотность пула соседей
различается). Глобальный w сидит на широком плато 0.5–0.65 (recon_blend), поэтому
гипотеза: мягкая смесь w(x) = Σ_s p_s(x)·w_s (или per-model w_m) даёт ≥0.005.

Честно покфолдно: w-таблицы и λ-таблицы для фолда f — только на OOF чужих фолдов;
λ-машина та же (источник × терциль). Веса применяются к тройке целиком (как w),
λ — поверх. Контроль: глобальный w (0.55/0.6) воспроизводит d3-числа.

Запуск (harness-venv, лёгкий — numpy, 1 поток):
  .../.venv/bin/python cases/ar09/analysis/d/recon_wmix.py \
    [--knn OOF_KNN.npy] [--lgb OOF_LGB.npy] [--tag TAG]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_d import B_AN, HERE, load_cache, score_triples  # noqa: E402
from recon_lambda import MIN_CELL, N_BUCKETS, fit_side, make_flat  # noqa: E402

W_GRID = np.round(np.arange(0.20, 0.86, 0.05), 3)


def blend_apply(knn: np.ndarray, lgb: np.ndarray, w_row: np.ndarray) -> np.ndarray:
    tri = w_row[:, None] * knn + (1.0 - w_row[:, None]) * lgb
    tri.sort(axis=1)
    return tri


def src_bucket_lambda(oof: np.ndarray, folds: np.ndarray, probas: np.ndarray,
                      true_s: np.ndarray, sources: list[str], flat: dict,
                      w_row: np.ndarray | None = None) -> np.ndarray:
    """Честная покфолдная λ «источник × терциль pred» поверх OOF-троек."""
    cal = oof.copy()
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1 / N_BUCKETS, 1 - 1 / N_BUCKETS,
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
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket_of[te]]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket_of[te]]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
    return cal


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--knn", default=str(HERE / "oof_knn_bge-e5-ms256.npy"))
    parser.add_argument("--lgb", default=str(B_AN / "oof_final.npy"))
    parser.add_argument("--tag", default="b3pair")
    args = parser.parse_args()

    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    models = cache["models"]
    true_m = np.array([models.index(r["model"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)
    knn = np.load(args.knn)
    if knn.ndim == 2 and knn.shape[1] > 3:  # матрица 6 признаков -> тройки
        knn = knn[:, :3].copy()
    lgb = np.load(args.lgb)
    out = {"w_grid": [float(w) for w in W_GRID], "knn": args.knn, "lgb": args.lgb}

    # --- контроль: глобальный w на сетке + λ (воспроизведение recon_2way)
    control = []
    for w in W_GRID:
        tri = blend_apply(knn, lgb, np.full(len(rows), float(w)))
        cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
        fm = score_triples(cal, rows)
        control.append({"w": float(w), "cal": round(fm["score"], 5),
                        "mae": round(fm["mae"], 5)})
        print(f"control w={w:.2f} cal={fm['score']:.5f}", flush=True)
    out["control_global_w"] = control

    # --- per-source w: w(x) = Σ_s p_s(x)·w_s, честно покфолдно (λ поверх, тоже честно)
    def fit_w_tables(tr: np.ndarray, by: np.ndarray, n_groups: int,
                     min_cell: int = 1000) -> np.ndarray:
        tab = np.zeros(n_groups)
        for gix in range(n_groups):
            g = tr[by[tr] == gix]
            if len(g) < min_cell:
                tab[gix] = -1.0  # маркер: fallback на глобальный
                continue
            best_w, best_val = None, None
            for w in W_GRID:
                tri = blend_apply(knn[g], lgb[g], np.full(len(g), float(w)))
                sc = score_triples(tri, [rows[i] for i in g])
                if best_val is None or sc["score"] < best_val:
                    best_w, best_val = float(w), sc["score"]
            tab[gix] = best_w
        return tab

    for tag, by, n_groups, soft in (("src", true_s, len(sources), True),
                                     ("model", true_m, len(models), False)):
        w_row = np.zeros(len(rows))
        tables = {}
        for fold in range(5):
            te = np.where(folds == fold)[0]
            tr = np.where(folds != fold)[0]
            tab = fit_w_tables(tr, by, n_groups)
            # глобальный w фолда как fallback для мелких ячеек
            glob_best, glob_val = None, None
            for w in W_GRID:
                tri = blend_apply(knn[tr], lgb[tr], np.full(len(tr), float(w)))
                sc = score_triples(tri, [rows[i] for i in tr])
                if glob_val is None or sc["score"] < glob_val:
                    glob_best, glob_val = float(w), sc["score"]
            tab = np.where(tab < 0, glob_best, tab)
            tables[fold] = tab.tolist()
            if soft:
                w_row[te] = probas[te] @ tab
            else:
                w_row[te] = tab[by[te]]
        tri = blend_apply(knn, lgb, w_row)
        raw = score_triples(tri, rows)
        cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
        fm = score_triples(cal, rows)
        out[f"per_{tag}"] = {
            "tables": tables, "raw": {k: round(v, 5) for k, v in raw.items()},
            "lambda": {k: round(v, 5) for k, v in fm.items()}}
        print(f"per-{tag}: raw={raw['score']:.5f} cal={fm['score']:.5f} "
              f"mae={fm['mae']:.5f}", flush=True)
        print(f"  tables={tables}", flush=True)

    (HERE / f"recon_wmix_{args.tag}.json").write_text(json.dumps(out, indent=2))
    print(f"saved recon_wmix_{args.tag}.json")


if __name__ == "__main__":
    main()
