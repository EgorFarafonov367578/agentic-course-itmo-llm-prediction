"""Разведка D: λ-обёртка b4/b5 (источник × терциль pred) на kNN-OOF конфига c4.

Механизм (из находок B): у kNN-интервалов условная ширина различается по источникам;
λ(x) = Σ_s p_s(x)·λ[s, b(x)] калибрует каждую сторону независимо (pinball разделим).
Честно покфолдно: таблицы и границы терцилей для фолда f обучаются на OOF чужих фолдов,
вероятности источника lr_proba_all.npy — кросс-фит по тем же фолдам.

Запуск (harness-venv): .../.venv/bin/python cases/ar09/analysis/d/recon_lambda.py
"""
from __future__ import annotations

import json

import numpy as np
from common_d import B_AN, HERE, load_cache, score_triples

GRID = np.round(np.arange(0.6, 2.01, 0.05), 3)
N_BUCKETS = 3
MIN_CELL = 300


def make_flat(rows: list[dict]) -> dict:
    """Развёрнутые ответы: y, w и номер строки каждого элемента."""
    y = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in rows])
    row = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                          for i, r in enumerate(rows)])
    return {"y": y, "w": w, "row": row}


def fit_side(oof: np.ndarray, flat: dict, g: np.ndarray, side: str) -> float:
    """Оптимальная λ для строк g (отсортированы); g — глобальные индексы строк."""
    boundary_col = 0 if side == "lo" else 2
    q = 0.1 if side == "lo" else 0.9
    q2 = 0.9 if side == "lo" else 0.1
    mask = np.isin(flat["row"], g)
    y, w = flat["y"][mask], flat["w"][mask]
    local = np.searchsorted(g, flat["row"][mask])
    pred = oof[g, 1]
    boundary = oof[g, boundary_col]
    best_lam, best_val = None, None
    for cand in GRID:
        v = pred + cand * (boundary - pred) if side == "hi" else pred - cand * (pred - boundary)
        u = y - v[local]
        val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
        if best_val is None or val < best_val:
            best_lam, best_val = float(cand), val
    return best_lam


def main() -> None:
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    oof = np.load(HERE / "oof_knn_c4.npy")

    n = len(rows)
    flat = make_flat(rows)

    results = {}

    # --- 1. глобальная λ (контроль: ожидание ~0.9527 при 0.9/0.9)
    cal = oof.copy()
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        lam = {}
        for side in ("lo", "hi"):
            lam[side] = fit_side(oof, flat, tr, side)
        cal[te, 0] = oof[te, 1] - lam["lo"] * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam["hi"] * (oof[te, 2] - oof[te, 1])
    results["global_lambda"] = {**score_triples(cal, rows), "lam": [lam["lo"], lam["hi"]]}
    print("global", json.dumps(results["global_lambda"]), flush=True)

    # --- 2. λ по источнику (без терцилей), мягкая смесь по probas
    def fit_src_tables(tr: np.ndarray, bucket_of=None):
        out = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), N_BUCKETS if bucket_of is not None else 1), np.nan)
            for s in range(len(sources)):
                if bucket_of is None:
                    g = tr[true_s[tr] == s]
                    if len(g) >= MIN_CELL:
                        tab[s, 0] = fit_side(oof, flat, g, side)
                else:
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
            out[side] = tab
        return out

    cal = oof.copy()
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        tabs = fit_src_tables(tr)
        lam_lo = probas[te] @ tabs["lo"][:, 0]
        lam_hi = probas[te] @ tabs["hi"][:, 0]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
    results["src_lambda"] = {**score_triples(cal, rows),
                             "lam_lo_src": tabs["lo"][:, 0].tolist(),
                             "lam_hi_src": tabs["hi"][:, 0].tolist()}
    print("src", json.dumps({k: v for k, v in results["src_lambda"].items()
                             if not k.startswith("lam")}), flush=True)

    # --- 3. λ «источник × терциль pred» (машина b4/b5)
    cal = oof.copy()
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
        bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
        tabs = fit_src_tables(tr, bucket_of=bucket_of)
        bucket_te = bucket_of[te]
        lam_lo = (probas[te] @ tabs["lo"])[np.arange(len(te)), bucket_te]
        lam_hi = (probas[te] @ tabs["hi"])[np.arange(len(te)), bucket_te]
        cal[te, 0] = oof[te, 1] - lam_lo * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam_hi * (oof[te, 2] - oof[te, 1])
    results["src_bucket_lambda"] = score_triples(cal, rows)
    print("src_bucket", json.dumps(results["src_bucket_lambda"]), flush=True)

    # --- 4. терцили без источника (разложение эффекта)
    cal = oof.copy()
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
        bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
        lam = {}
        for side in ("lo", "hi"):
            tab = np.zeros(N_BUCKETS)
            for b in range(N_BUCKETS):
                g = tr[bucket_of[tr] == b]
                tab[b] = fit_side(oof, flat, g, side)
            lam[side] = tab
        b_te = bucket_of[te]
        cal[te, 0] = oof[te, 1] - lam["lo"][b_te] * (oof[te, 1] - oof[te, 0])
        cal[te, 2] = oof[te, 1] + lam["hi"][b_te] * (oof[te, 2] - oof[te, 1])
    results["bucket_only_lambda"] = score_triples(cal, rows)
    print("bucket_only", json.dumps(results["bucket_only_lambda"]), flush=True)

    # --- продакшн-таблица src×bucket по всем OOF (для кандидата)
    edges = np.quantile(oof[:, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                               N_BUCKETS - 1))
    bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
    tabs = fit_src_tables(np.arange(n), bucket_of=bucket_of)
    results["production"] = {
        "edges": [float(e) for e in edges],
        "lam_lo": tabs["lo"].tolist(), "lam_hi": tabs["hi"].tolist(),
        "classes": sources,
    }
    (HERE / "recon_lambda.json").write_text(json.dumps(results, indent=2))
    print("saved recon_lambda.json")


if __name__ == "__main__":
    main()
