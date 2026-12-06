"""Разведка D: 2-way kNN (две модели эмбеддингов @256) + ядро длины + λ и блендинг с b3.

Контекст: dedicated 3-way = 77–78 с/батч — не проходит требование финалиста ≤60 с.
2-way (e5+одна лёгкая) — тайминг-класс ~50–60 с. Готовые кэши C: emb_ens-bge-e5-ms256;
MiniLM+e5 @256 кодируется отдельно (emb_ens-minilm-e5-ms256). Ожидание CV — между
e5-only 0.9754 и 3-way 0.9527 (после λ).

Запуск (harness-venv, средняя нагрузка ~1 мин; не во время чужих замеров):
  .../.venv/bin/python cases/ar09/analysis/d/recon_2way.py [--emb NAME.npy] [--tag TAG]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from common_d import B_AN, HERE, build_oof, load_cache, score_triples
from recon_lambda import MIN_CELL, N_BUCKETS, fit_side, make_flat


def src_bucket_lambda(oof: np.ndarray, rows: list[dict], folds: np.ndarray,
                      probas: np.ndarray, true_s: np.ndarray, sources: list[str],
                      flat: dict) -> np.ndarray:
    """Честная покфолдная λ-калибровка «источник × терциль pred» поверх OOF-троек."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", default="emb_ens-bge-e5-ms256.npy")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--tau-len", type=float, default=0.5)
    args = parser.parse_args()
    tag = args.tag or args.emb.replace("emb_ens-", "").replace(".npy", "")

    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)

    oof = build_oof(k=args.k, tau_len=args.tau_len, emb_name=args.emb)
    np.save(HERE / f"oof_knn_{tag}.npy", oof)
    raw = score_triples(oof, rows)
    print(f"[{tag}] raw CV={raw['score']:.5f} mae={raw['mae']:.5f} cov={raw['coverage']:.3f} "
          f"width={raw['width']:.3f}", flush=True)

    cal = src_bucket_lambda(oof, rows, folds, probas, true_s, sources, flat)
    cal_fm = score_triples(cal, rows)
    print(f"[{tag}] +src-bucket λ CV={cal_fm['score']:.5f} mae={cal_fm['mae']:.5f} "
          f"cov={cal_fm['coverage']:.3f} width={cal_fm['width']:.3f}", flush=True)

    # Блендинг с b3 + λ (как d2): сетка весов.
    lgb_oof = np.load(B_AN / "oof_final.npy")
    best = None
    grid = []
    for w in np.round(np.arange(0.4, 0.85, 0.05), 2):
        blend = w * oof + (1.0 - w) * lgb_oof
        blend.sort(axis=1)
        bcal = src_bucket_lambda(blend, rows, folds, probas, true_s, sources, flat)
        fm = score_triples(bcal, rows)
        grid.append({"w_knn": float(w), "raw": round(score_triples(blend, rows)["score"], 5),
                     "cal": round(fm["score"], 5), "mae": round(fm["mae"], 5)})
        print(f"[{tag}] blend w={w:.2f}: raw={grid[-1]['raw']:.5f} cal={fm['score']:.5f}",
              flush=True)
        if best is None or fm["score"] < best[1]:
            best = (float(w), fm["score"], fm)
    result = {"emb": args.emb, "k": args.k, "tau_len": args.tau_len,
              "raw": {k: round(v, 5) for k, v in raw.items()},
              "lambda": {k: round(v, 5) for k, v in cal_fm.items()},
              "blend_grid": grid,
              "blend_best": {"w": best[0], "score": best[1],
                             "metrics": {k: round(v, 5) for k, v in best[2].items()}}}
    out = HERE / f"recon_2way_{tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
