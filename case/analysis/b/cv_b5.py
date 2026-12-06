"""Честный family-CV кандидата b5: ансамбль 3 конфигов LGB + пер-источниковая λ.

Конфиги на общих признаках (70 базовых + OOF-вероятности источника + model_code):
- D1: SVD100, 400 раундов lr 0.05;
- D3: SVD100, 800 раундов lr 0.03;
- E200: SVD200, 400 раундов lr 0.05.
Тройки усредняются в log1p, сортируются; калибровка λ(x)=Σ_s p_s(x)·λ[s, b(x)]
по терцилям предсказанной медианы, λ-таблицы честно покфолдные (обучение на OOF
чужих фолдов). Продакшн-таблицы по всем OOF. Запуск harness-venv python.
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
from features import row_features  # noqa: E402

from common import load_rows, score_rows  # noqa: E402

ROWS = load_rows()
HERE = Path(__file__).resolve().parent
LR_PROBA = np.load(HERE / "lr_proba_all.npy")
LR_CLASSES = json.loads((HERE / "recon_source_lr.json").read_text())["classes"]
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)
N_BUCKETS = 3
MIN_CELL = 300
BASE = dict(objective="quantile", alpha=0.0, num_leaves=63, min_data_in_leaf=400,
            feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
            num_threads=4, verbose=-1, seed=17)
t0 = time.time()

models = sorted({r["model"] for r in ROWS})
model_code = {m: i for i, m in enumerate(models)}
prompts = [r["prompt"] for r in ROWS]
folds = np.array([r["fold"] for r in ROWS])
true_s = np.array([LR_CLASSES.index(r["source"]) for r in ROWS], dtype=np.int64)

feature_rows = []
for i, r in enumerate(ROWS):
    feats = row_features(r["prompt"], r["model"], r["input_tokens"])
    feats.pop("model")
    feats.update({f"src_{c}": float(LR_PROBA[i][j]) for j, c in enumerate(LR_CLASSES)})
    feature_rows.append(feats)
base_names = sorted(feature_rows[0])
X_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                   for f, r in zip(feature_rows, ROWS, strict=True)], dtype=np.float32)
names = base_names + ["model_code"]
print(f"base features: {X_base.shape[1]}, {time.time() - t0:.0f}s", flush=True)

row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                          for i, r in enumerate(ROWS)])
y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])

CONFIGS = {"D1": {"svd": 100, "params": {**BASE, "learning_rate": 0.05}, "rounds": 400},
           "D3": {"svd": 100, "params": {**BASE, "learning_rate": 0.03}, "rounds": 800},
           "E200": {"svd": 200, "params": {**BASE, "learning_rate": 0.05}, "rounds": 400}}

oof = np.zeros((len(ROWS), 3), dtype=np.float64)
for fold in range(5):
    tr_rows = np.where(folds != fold)[0]
    te_rows = np.where(folds == fold)[0]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                          lowercase=True, strip_accents="unicode")
    X_tr_text = vec.fit_transform([prompts[i] for i in tr_rows])
    X_te_text = vec.transform([prompts[i] for i in te_rows])
    svd_cache = {}
    for n_svd in (100, 200):
        svd = TruncatedSVD(n_components=n_svd, random_state=17)
        Z_tr = svd.fit_transform(X_tr_text)
        Z_te = svd.transform(X_te_text)
        Z = np.zeros((len(ROWS), n_svd), dtype=np.float32)
        Z[tr_rows] = Z_tr.astype(np.float32)
        Z[te_rows] = Z_te.astype(np.float32)
        svd_cache[n_svd] = Z
    fold_pred = np.zeros((len(te_rows), 3))
    for cname, cfg in CONFIGS.items():
        Z = svd_cache[cfg["svd"]]
        X = np.concatenate([X_base, Z], axis=1)
        fold_names = names + [f"svd{i}" for i in range(Z.shape[1])]
        tr_exp = folds[row_idx] != fold
        dtrain = lgb.Dataset(X[row_idx][tr_exp], label=y_all[tr_exp], weight=w_all[tr_exp],
                             feature_name=fold_names, categorical_feature=["model_code"],
                             free_raw_data=False)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**cfg["params"], "alpha": alpha}, dtrain,
                                num_boost_round=cfg["rounds"])
            pred[:, a] = booster.predict(X[te_rows])
        fold_pred += pred / len(CONFIGS)
        print(f"fold {fold} {cname}: done ({time.time() - t0:.0f}s)", flush=True)
    fold_pred.sort(axis=1)
    oof[te_rows] = fold_pred

np.save(HERE / "oof_b5.npy", oof)
predictions = {r["id"]: (float(np.expm1(oof[i, 1])), float(np.expm1(oof[i, 0])),
                         float(np.expm1(oof[i, 2]))) for i, r in enumerate(ROWS)}
raw_total = score_rows(predictions, ROWS)
print(f"ENSEMBLE raw CV={raw_total['score']:.4f} mae={raw_total['mae']:.4f} "
      f"cov={raw_total['coverage']:.3f} width={raw_total['width']:.3f}", flush=True)


def flat_targets(idx: np.ndarray):
    y = np.concatenate([np.log1p(np.array(ROWS[i]["outputs"], dtype=np.float64)) for i in idx])
    w = np.concatenate([np.full(len(ROWS[i]["outputs"]), 1.0 / len(ROWS[i]["outputs"]))
                        for i in idx])
    local = np.concatenate([np.full(len(ROWS[i]["outputs"]), j, dtype=np.int64)
                            for j, i in enumerate(idx)])
    return y, w, local


def fit_side(g: np.ndarray, side: str) -> float:
    boundary_col = 0 if side == "lo" else 2
    q = 0.1 if side == "lo" else 0.9
    q2 = 0.9 if side == "lo" else 0.1
    y, w, local = flat_targets(g)
    pred = oof[g, 1]
    boundary = oof[g, boundary_col]
    best_lam, best_val = None, None
    for cand in GRID:
        v = pred + cand * (boundary - pred)
        val = float(np.sum(w * np.maximum(q * (y - v[local]), -q2 * (y - v[local]))))
        if best_val is None or val < best_val:
            best_lam, best_val = float(cand), val
    return best_lam


def fit_tables(tr_rows: np.ndarray):
    edges = np.quantile(oof[tr_rows, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                     N_BUCKETS - 1))
    bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
    tables = {}
    for side in ("lo", "hi"):
        lams = np.full((len(LR_CLASSES), N_BUCKETS), np.nan)
        for s in range(len(LR_CLASSES)):
            for b in range(N_BUCKETS):
                g = tr_rows[(true_s[tr_rows] == s) & (bucket_of[tr_rows] == b)]
                if len(g) < MIN_CELL:
                    continue
                lams[s, b] = fit_side(g, side)
        for s in range(len(LR_CLASSES)):
            ok = ~np.isnan(lams[s])
            if ok.any() and not ok.all():
                lams[s] = np.where(ok, lams[s], float(np.mean(lams[s][ok])))
        nan_sources = np.isnan(lams[:, 0])
        if nan_sources.any():
            lams[nan_sources] = np.nanmean(lams, axis=0)
        tables[side] = lams
    return tables, edges


def apply_tables(te_rows: np.ndarray, tables, edges):
    bucket = np.searchsorted(edges, oof[:, 1], side="right")
    out = oof.copy()
    pick = np.arange(len(ROWS))
    row_lo = (LR_PROBA @ tables["lo"])[pick, bucket]
    row_hi = (LR_PROBA @ tables["hi"])[pick, bucket]
    out[:, 0] = out[:, 1] - row_lo * (out[:, 1] - out[:, 0])
    out[:, 2] = out[:, 1] + row_hi * (out[:, 2] - out[:, 1])
    return out[te_rows]


cal_folds = {}
cal_predictions = {}
for fold in range(5):
    te = folds == fold
    tables, edges = fit_tables(np.where(~te)[0])
    cal = apply_tables(np.where(te)[0], tables, edges)
    for j, i in enumerate(np.where(te)[0]):
        cal_predictions[ROWS[i]["id"]] = (float(np.expm1(cal[j, 1])), float(np.expm1(cal[j, 0])),
                                          float(np.expm1(cal[j, 2])))
    fm = score_rows({r["id"]: cal_predictions[r["id"]] for r in ROWS if r["fold"] == fold},
                    [r for r in ROWS if r["fold"] == fold])
    cal_folds[fold] = fm
    print(f"fold {fold}: calibrated score={fm['score']:.4f} cov={fm['coverage']:.3f} "
          f"width={fm['width']:.3f}", flush=True)
total_cal = score_rows(cal_predictions, ROWS)
prod_tables, prod_edges = fit_tables(np.arange(len(ROWS)))
print(f"TOTAL raw={raw_total['score']:.4f} | src-bucket calibrated CV={total_cal['score']:.4f} "
      f"mae={total_cal['mae']:.4f} cov={total_cal['coverage']:.3f} width={total_cal['width']:.3f}",
      flush=True)

HERE.joinpath("cv_b5.json").write_text(json.dumps(
    {"configs": {k: {"svd": c["svd"], "rounds": c["rounds"],
                     "lr": c["params"]["learning_rate"]} for k, c in CONFIGS.items()},
     "raw": raw_total,
     "calibrated": {"total": total_cal, "per_fold": cal_folds},
     "production": {"edges": [float(e) for e in prod_edges],
                    "lam_lo": prod_tables["lo"].tolist(),
                    "lam_hi": prod_tables["hi"].tolist()}}, indent=2) + "\n")
print("saved cv_b5.json", f"{time.time() - t0:.0f}s")
