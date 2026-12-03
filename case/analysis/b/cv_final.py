"""Финальный CV конфига D1: SVD-100 признаки + LightGBM quantile + калибровка λ.

Честная схема: в каждом фолде TF-IDF и SVD обучаются только на 4 train-фолдах;
вероятности источника — глобальные OOF (lr_proba_all.npy, как в пробах). OOF-тройки
всех строк сохраняются (oof_final.npy, порядок load_rows()). Калибровка честная
покфолдная: для фолда f λ_lo/λ_hi подбираются только по OOF остальных фолдов и
применяются к f. Отдельно — «продакшн»-λ по всем OOF (её шлёт fit.py кандидата).
Запуск harness-venv python.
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
from common import load_rows, score_rows  # noqa: E402
from features import row_features  # noqa: E402

ROWS = load_rows()
HERE = Path(__file__).resolve().parent
LR_PROBA = np.load(HERE / "lr_proba_all.npy")
LR_CLASSES = json.loads((HERE / "recon_source_lr.json").read_text())["classes"]
N_SVD = 100
PARAMS = dict(objective="quantile", alpha=0.0, learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.8,
              bagging_freq=1, num_threads=4, verbose=-1, seed=17)
ROUNDS = 400
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)
t0 = time.time()

models = sorted({r["model"] for r in ROWS})
model_code = {m: i for i, m in enumerate(models)}
prompts = [r["prompt"] for r in ROWS]
folds = np.array([r["fold"] for r in ROWS])
feature_rows = []
for i, r in enumerate(ROWS):
    feats = row_features(r["prompt"], r["model"], r["input_tokens"])
    feats.pop("model")
    feats.update({f"src_{c}": float(LR_PROBA[i][j]) for j, c in enumerate(LR_CLASSES)})
    feature_rows.append(feats)
base_names = sorted(feature_rows[0])
X_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                   for f, r in zip(feature_rows, ROWS)], dtype=np.float32)
names = base_names + ["model_code"]
print(f"base features: {X_base.shape[1]}, {time.time() - t0:.0f}s", flush=True)

row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64) for i, r in enumerate(ROWS)])
y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])

oof = np.zeros((len(ROWS), 3), dtype=np.float64)
per_fold_raw = {}
for fold in range(5):
    tr_mask = folds != fold
    tr_rows = np.where(tr_mask)[0]
    te_rows = np.where(folds == fold)[0]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                          lowercase=True, strip_accents="unicode")
    X_tr_text = vec.fit_transform([prompts[i] for i in tr_rows])
    svd = TruncatedSVD(n_components=N_SVD, random_state=17)
    Z_tr = svd.fit_transform(X_tr_text)
    Z_te = svd.transform(vec.transform([prompts[i] for i in te_rows]))
    Z_all = np.zeros((len(ROWS), N_SVD), dtype=np.float32)
    Z_all[tr_rows] = Z_tr.astype(np.float32)
    Z_all[te_rows] = Z_te.astype(np.float32)
    X = np.concatenate([X_base, Z_all], axis=1)
    fold_names = names + [f"svd{i}" for i in range(N_SVD)]
    X_exp = X[row_idx]
    tr_exp = tr_mask[row_idx]
    dtrain = lgb.Dataset(X_exp[tr_exp], label=y_all[tr_exp], weight=w_all[tr_exp],
                         feature_name=fold_names, categorical_feature=["model_code"],
                         free_raw_data=False)
    pred = np.zeros((len(te_rows), 3))
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
        pred[:, a] = booster.predict(X[te_rows])
    pred.sort(axis=1)
    oof[te_rows] = pred
    predictions = {ROWS[i]["id"]: (float(np.expm1(pred[j, 1])), float(np.expm1(pred[j, 0])),
                                   float(np.expm1(pred[j, 2])))
                   for j, i in enumerate(te_rows)}
    fm = score_rows(predictions, [r for r in ROWS if r["fold"] == fold])
    per_fold_raw[fold] = fm
    print(f"fold {fold}: raw score={fm['score']:.4f} mae={fm['mae']:.4f} "
          f"cov={fm['coverage']:.3f} width={fm['width']:.3f} ({time.time() - t0:.0f}s)", flush=True)

np.save(HERE / "oof_final.npy", oof)


def flat_targets(row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Развёрнутые ответы строк row_ids: (y log1p, веса 1/k, локальный индекс строки)."""
    y = np.concatenate([np.log1p(np.array(ROWS[i]["outputs"], dtype=np.float64))
                        for i in row_ids])
    w = np.concatenate([np.full(len(ROWS[i]["outputs"]), 1.0 / len(ROWS[i]["outputs"]))
                        for i in row_ids])
    local = np.concatenate([np.full(len(ROWS[i]["outputs"]), j, dtype=np.int64)
                            for j, i in enumerate(row_ids)])
    return y, w, local


def fit_lambdas(triples: np.ndarray, row_ids: np.ndarray) -> tuple[float, float]:
    """(λ_lo, λ_hi) по строкам row_ids: независимые 1-D переборы (pinball-части разделимы)."""
    y, w, local = flat_targets(row_ids)
    pred = triples[row_ids, 1]
    gap_lo = pred - triples[row_ids, 0]
    gap_hi = triples[row_ids, 2] - pred

    def best(grid_values: np.ndarray, q: float) -> float:
        scores = []
        for lam in GRID:
            cand = grid_values["pred"] + (1.0 if q > 0.5 else -1.0) * lam * grid_values["gap"]
            u = y - cand[local]
            scores.append((float(np.sum(w * np.maximum(q * u, (q - 1.0) * u))), float(lam)))
        return min(scores)[1]

    lam_lo = best({"pred": pred, "gap": gap_lo}, 0.1)
    lam_hi = best({"pred": pred, "gap": gap_hi}, 0.9)
    return lam_lo, lam_hi


def apply_lambda(triples: np.ndarray, lam_lo: float, lam_hi: float) -> np.ndarray:
    out = triples.copy()
    out[:, 0] = triples[:, 1] - lam_lo * (triples[:, 1] - triples[:, 0])
    out[:, 2] = triples[:, 1] + lam_hi * (triples[:, 2] - triples[:, 1])
    return out


per_fold_cal = {}
for fold in range(5):
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]
    lam_lo, lam_hi = fit_lambdas(oof, tr)
    cal = apply_lambda(oof[te], lam_lo, lam_hi)
    predictions = {ROWS[i]["id"]: (float(np.expm1(cal[j, 1])), float(np.expm1(cal[j, 0])),
                                   float(np.expm1(cal[j, 2]))) for j, i in enumerate(te)}
    fm = score_rows(predictions, [r for r in ROWS if r["fold"] == fold])
    per_fold_cal[fold] = {**fm, "lam_lo": lam_lo, "lam_hi": lam_hi}
    print(f"fold {fold}: calibrated λ=({lam_lo:.2f},{lam_hi:.2f}) score={fm['score']:.4f} "
          f"cov={fm['coverage']:.3f} width={fm['width']:.3f}", flush=True)

raw_predictions = {r["id"]: (float(np.expm1(oof[i, 1])), float(np.expm1(oof[i, 0])),
                             float(np.expm1(oof[i, 2]))) for i, r in enumerate(ROWS)}
total_raw = score_rows(raw_predictions, ROWS)
cal_predictions = {}
for fold in range(5):
    te = np.where(folds == fold)[0]
    c = per_fold_cal[fold]
    cal = apply_lambda(oof[te], c["lam_lo"], c["lam_hi"])
    for j, i in enumerate(te):
        cal_predictions[ROWS[i]["id"]] = (float(np.expm1(cal[j, 1])), float(np.expm1(cal[j, 0])),
                                          float(np.expm1(cal[j, 2])))
total_cal = score_rows(cal_predictions, ROWS)
prod_lam = fit_lambdas(oof, np.arange(len(ROWS)))
print(f"TOTAL raw CV={total_raw['score']:.4f} (mae={total_raw['mae']:.4f}) | "
      f"calibrated(honest per-fold λ) CV={total_cal['score']:.4f} mae={total_cal['mae']:.4f} "
      f"cov={total_cal['coverage']:.3f} width={total_cal['width']:.3f} | "
      f"production λ=({prod_lam[0]:.2f},{prod_lam[1]:.2f})")

HERE.joinpath("cv_final.json").write_text(json.dumps(
    {"config": {**PARAMS, "rounds": ROUNDS, "svd": N_SVD},
     "raw": {"total": total_raw, "per_fold": per_fold_raw},
     "calibrated": {"total": total_cal, "per_fold": per_fold_cal},
     "production_lambda": {"lam_lo": prod_lam[0], "lam_hi": prod_lam[1]}}, indent=2) + "\n")
print("saved cv_final.json", f"{time.time() - t0:.0f}s")
