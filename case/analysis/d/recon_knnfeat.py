"""Разведка D: признаки kNN (квантили соседей, s_max, близость длины) в LightGBM B.

Механизм: медиана LGB застряла на MAE 0.500 (находки B — «семантический резерв»);
kNN-тройки несут сигнал семантики соседей (MAE 0.488). Добавка kNN-признаков в LGB
может дать регрессию лучше обеих веток, а смесь/λ поверх — меньше 0.914 (d2).

Честно: kNN-признаки строки — из чужих фолдов (тот же OOF-механизм), TF-IDF+SVD
и бустеры в каждом фолде — на 4 фолдах; src-вероятности — глобальный кросс-фит B.
Запуск (harness-venv, 4 потока, один тяжёлый процесс):
  .../.venv/bin/python cases/ar09/analysis/d/recon_knnfeat.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/egor/study/agents/project/arena-main-wt-b/cases/ar09/analysis/b")
from common_d import B_AN, C_AN, HERE, load_cache, score_triples  # noqa: E402
from features import row_features  # noqa: E402

K, KERNEL_TAU, TAU_LEN = 50, 0.10, 0.5
MAX_ANS = 30
N_SVD = 100
LGB_PARAMS = dict(objective="quantile", alpha=0.0, learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, num_threads=4, verbose=-1, seed=17)
ROUNDS = 400
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                         lowercase=True, strip_accents="unicode")
W_BLEND = 0.6
GRID = np.round(np.arange(0.6, 2.01, 0.05), 3)
N_BUCKETS, MIN_CELL = 3, 300


def build_oof_feats(k: int = K, tau_len: float = TAU_LEN,
                    emb_name: str = "emb_ens3-ms256.npy") -> np.ndarray:
    """OOF-матрица признаков kNN: lo, pred, hi, s_max, mean|Δlog|, mean weight. (n, 6)."""
    cache = load_cache()
    rows, prompts = cache["rows"], cache["prompts"]
    pidx, models = cache["pidx"], cache["models"]
    pair, pair_tok = {}, {}
    prompt_fold = np.zeros(len(prompts), dtype=np.int64)
    for r in rows:
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        pair[key] = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        prompt_fold[key[0]] = r["fold"]
    emb = np.load(C_AN / emb_name).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    row_of_pair: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rows):
        row_of_pair.setdefault((pidx[r["prompt_id"]], models.index(r["model"])), []).append(i)

    feats = np.zeros((len(rows), 6), dtype=np.float64)
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair if mm == m), dtype=np.int64)
        pool_values = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_base = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_logtok = np.zeros(len(have), dtype=np.float64)
        for i, p in enumerate(have):
            ys = pair[(int(p), m)]
            pool_values[i, :len(ys)] = ys
            pool_base[i, :len(ys)] = 1.0 / len(ys)
            pool_logtok[i] = pair_tok[(int(p), m)]
        emb_m = np.ascontiguousarray(emb[have])
        for f in range(5):
            pool = np.flatnonzero(prompt_fold[have] != f)
            quer = np.flatnonzero(prompt_fold[have] == f)
            if len(quer) == 0:
                continue
            sims = emb_m[quer] @ emb_m[pool].T
            kk = min(200, len(pool))
            part_ix = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            rowsort = np.take_along_axis(sims, part_ix, axis=1)
            order = np.argsort(-rowsort, axis=1, kind="stable")
            top_pos = np.take_along_axis(part_ix, order, axis=1)
            top_sim = np.take_along_axis(rowsort, order, axis=1)
            pos = top_pos[:, :k]
            s = top_sim[:, :k].astype(np.float64)
            w = np.exp((s - s[:, :1]) / KERNEL_TAU)
            pl_logtok = pool_logtok[pool]
            dl = np.abs(pl_logtok[pos] - pool_logtok[quer][:, None])
            wf = w * np.exp(-dl / tau_len)
            v = pool_values[pool][pos]
            bw = pool_base[pool][pos] * wf[..., None]
            v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
            sorted_ix = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, sorted_ix, axis=1)
            cw = np.cumsum(np.take_along_axis(bw, sorted_ix, axis=1), axis=1)
            total = cw[:, -1:]
            out = []
            for q in (0.1, 0.5, 0.9):
                hit = cw >= q * total
                pp = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
                out.append(np.take_along_axis(vs, pp[:, None], axis=1)[:, 0])
            block = np.stack([np.clip(out[0], 0.0, None), out[1], out[2],
                              s[:, 0], dl.mean(axis=1), wf.mean(axis=1)], axis=1)
            for j, qi in enumerate(quer):
                for i in row_of_pair[(int(have[qi]), m)]:
                    feats[i] = block[j]
    return feats


def main() -> None:
    t0 = time.time()
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")

    knn_oof = np.load(HERE / "oof_knn_c4.npy")
    feats = build_oof_feats()
    np.save(HERE / "oof_knn_feats.npy", feats)
    tri_check = feats[:, :3]
    print(f"kNN feats max|lo-pred-hi diff| vs oof_knn: "
          f"{np.abs(tri_check - knn_oof).max():.2e} ({time.time() - t0:.0f}s)", flush=True)

    models_list = sorted({r["model"] for r in rows})
    model_code = {m: i for i, m in enumerate(models_list)}
    texts_rows = [r["prompt"] if "prompt" in r else None for r in rows]
    # prompt-текста в cache нет — читаем train один раз по prompt_id
    import json as jsonlib
    train_path = Path("/home/egor/study/agents/project/arena-main/cases/ar09/dataset"
                       "/data/castillo.train.jsonl")
    texts_by_pid = {}
    with train_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = jsonlib.loads(line)
            texts_by_pid.setdefault(rec["meta"]["prompt_id"], rec["input"]["prompt"])
    texts_rows = [texts_by_pid[r["prompt_id"]] for r in rows]
    assert len(texts_rows) == len(rows)

    feature_rows = []
    for i, r in enumerate(rows):
        f = row_features(texts_rows[i], r["model"], r["input_tokens"])
        f.pop("model")
        f.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(sources)})
        f.update({"knn_lo": float(feats[i, 0]), "knn_pred": float(feats[i, 1]),
                  "knn_hi": float(feats[i, 2]), "knn_smax": float(feats[i, 3]),
                  "knn_dlog": float(feats[i, 4]), "knn_wmean": float(feats[i, 5])})
        feature_rows.append(f)
    base_names = sorted(feature_rows[0])
    x_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                       for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32)
    names = base_names + ["model_code"]
    row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                              for i, r in enumerate(rows)])
    y_all = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in rows])
    print(f"base features: {x_base.shape[1]} ({time.time() - t0:.0f}s)", flush=True)

    oof = np.zeros((len(rows), 3), dtype=np.float64)
    for fold in range(5):
        tr_rows = np.where(folds != fold)[0]
        te_rows = np.where(folds == fold)[0]
        vec_f = TfidfVectorizer(**VECTORIZER_KWARGS)
        x_tr_text = vec_f.fit_transform([texts_rows[i] for i in tr_rows])
        svd_f = TruncatedSVD(n_components=N_SVD, random_state=17)
        z_tr = svd_f.fit_transform(x_tr_text)
        z_te = svd_f.transform(vec_f.transform([texts_rows[i] for i in te_rows]))
        z = np.zeros((len(rows), N_SVD), dtype=np.float32)
        z[tr_rows] = z_tr.astype(np.float32)
        z[te_rows] = z_te.astype(np.float32)
        x = np.concatenate([x_base, z], axis=1)
        fold_names = names + [f"svd{i}" for i in range(N_SVD)]
        tr_exp = folds[row_idx] != fold
        dtrain = lgb.Dataset(x[row_idx][tr_exp], label=y_all[tr_exp], weight=w_all[tr_exp],
                             feature_name=fold_names, categorical_feature=["model_code"],
                             free_raw_data=False)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**LGB_PARAMS, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
            pred[:, a] = booster.predict(x[te_rows])
        pred.sort(axis=1)
        oof[te_rows] = pred
        fm = score_triples(pred, [rows[i] for i in te_rows])
        print(f"fold {fold}: raw={fm['score']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    lgb_raw = score_triples(oof, rows)
    print(f"LGB+kNNfeats raw CV={lgb_raw['score']:.5f} mae={lgb_raw['mae']:.5f} "
          f"cov={lgb_raw['coverage']:.3f}", flush=True)

    # Смесь с kNN + λ «источник × терциль» (как у d2).
    blend = W_BLEND * knn_oof + (1.0 - W_BLEND) * oof
    blend.sort(axis=1)
    blend_raw = score_triples(blend, rows)
    y_flat = np.concatenate([np.log1p(np.asarray(r["outputs"], dtype=np.float64)) for r in rows])
    w_flat = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in rows])
    row_flat = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                               for i, r in enumerate(rows)])

    def fit_side(g: np.ndarray, side: str) -> float:
        boundary_col = 0 if side == "lo" else 2
        q = 0.1 if side == "lo" else 0.9
        q2 = 0.9 if side == "lo" else 0.1
        mask = np.isin(row_flat, g)
        y, w = y_flat[mask], w_flat[mask]
        local = np.searchsorted(g, row_flat[mask])
        pred, boundary = blend[g, 1], blend[g, boundary_col]
        best_lam, best_val = None, None
        for cand in GRID:
            v = (pred + cand * (boundary - pred) if side == "hi"
                 else pred - cand * (pred - boundary))
            u = y - v[local]
            val = float(np.sum(w * np.maximum(q * u, -q2 * u)))
            if best_val is None or val < best_val:
                best_lam, best_val = float(cand), val
        return best_lam

    cal = blend.copy()
    for fold in range(5):
        te = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        edges = np.quantile(blend[tr, 1], np.linspace(1 / 3, 2 / 3, 2))
        bucket_of = np.searchsorted(edges, blend[:, 1], side="right")
        tabs = {}
        for side in ("lo", "hi"):
            tab = np.full((len(sources), N_BUCKETS), np.nan)
            for s in range(len(sources)):
                for b in range(N_BUCKETS):
                    g = tr[(true_s[tr] == s) & (bucket_of[tr] == b)]
                    if len(g) < MIN_CELL:
                        continue
                    tab[s, b] = fit_side(g, side)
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
        cal[te, 0] = blend[te, 1] - lam_lo * (blend[te, 1] - blend[te, 0])
        cal[te, 2] = blend[te, 1] + lam_hi * (blend[te, 2] - blend[te, 1])
    cal_honest = score_triples(cal, rows)
    print(f"BLEND(w={W_BLEND}) raw={blend_raw['score']:.5f} mae={blend_raw['mae']:.5f} | "
          f"+src-bucket λ honest CV={cal_honest['score']:.5f} mae={cal_honest['mae']:.5f} "
          f"cov={cal_honest['coverage']:.3f} width={cal_honest['width']:.3f}", flush=True)

    (HERE / "recon_knnfeat.json").write_text(json.dumps({
        "lgb_knnfeat_raw": lgb_raw, "blend_raw": blend_raw, "blend_lambda": cal_honest,
        "w_blend": W_BLEND, "seconds": time.time() - t0}, indent=2))
    print("saved recon_knnfeat.json", f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
