"""CV LightGBM quantile (b3): признаки строки + OOF-вероятности источника из LR.

Схема CV та же: fold = sha256('ar09-c1-cv:'+family)[:8] % 5. Ответы строки разворачиваются
по одному на обучение с весом 1/k (в точности pinball-метрика). Запуск harness-venv python.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_rows, score_rows  # noqa: E402
from features import row_features  # noqa: E402

ROWS = load_rows()
LR_PROBA = np.load(Path(__file__).resolve().parent / "lr_proba_all.npy")
LR_CLASSES = json.loads((Path(__file__).resolve().parent / "recon_source_lr.json").read_text())["classes"]
PARAMS_BASE = dict(objective="quantile", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                   feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                   num_threads=4, verbose=-1, seed=17)
ROUNDS = 400
ALPHAS = (0.1, 0.5, 0.9)

t0 = time.time()
models = sorted({r["model"] for r in ROWS})
model_code = {m: i for i, m in enumerate(models)}
feature_rows = []
for i, r in enumerate(ROWS):
    feats = row_features(r["prompt"], r["model"], r["input_tokens"])
    feats.pop("model")
    feats.update({f"src_{c}": float(LR_PROBA[i][j]) for j, c in enumerate(LR_CLASSES)})
    feature_rows.append(feats)
names = sorted(feature_rows[0])
X = np.array([[f[k] for k in names] + [float(model_code[r["model"]])] for f, r in zip(feature_rows, ROWS)],
             dtype=np.float32)
names = names + ["model_code"]
print(f"features: {len(names)} (последняя — model_code, категориальная), {time.time() - t0:.0f}s", flush=True)

folds = np.array([r["fold"] for r in ROWS])
# Разворот ответов: индекс строки, значение, вес
row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64) for i, r in enumerate(ROWS)])
y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])
print(f"expanded samples: {len(y_all)}, {time.time() - t0:.0f}s", flush=True)

X_exp = X[row_idx]
predictions: dict[str, tuple[float, float, float]] = {}
per_fold = {}
for fold in range(5):
    tr = folds[row_idx] != fold
    te_rows = np.where(folds == fold)[0]
    dtrain = lgb.Dataset(X_exp[tr], label=y_all[tr], weight=w_all[tr],
                         feature_name=names, categorical_feature=["model_code"],
                         free_raw_data=False)
    fold_pred = np.zeros((len(te_rows), 3))
    for a, alpha in enumerate(ALPHAS):
        booster = lgb.train({**PARAMS_BASE, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
        fold_pred[:, a] = booster.predict(X[te_rows])
    violations = int(np.sum(~((fold_pred[:, 0] <= fold_pred[:, 1]) & (fold_pred[:, 1] <= fold_pred[:, 2]))))
    fold_pred.sort(axis=1)  # монотонность lo <= pred <= hi сортировкой тройки
    pred_tok, lo_tok, hi_tok = (np.expm1(fold_pred[:, 1]), np.expm1(fold_pred[:, 0]),
                                np.expm1(fold_pred[:, 2]))
    for j, i in enumerate(te_rows):
        predictions[ROWS[i]["id"]] = (float(pred_tok[j]), float(lo_tok[j]), float(hi_tok[j]))
    fm = score_rows({ROWS[i]["id"]: predictions[ROWS[i]["id"]] for i in te_rows},
                    [r for r in ROWS if r["fold"] == fold])
    per_fold[fold] = {**fm, "order_violations": violations}
    print(f"fold {fold}: score={fm['score']:.4f} mae={fm['mae']:.4f} cov={fm['coverage']:.3f} "
          f"width={fm['width']:.3f} ({time.time() - t0:.0f}s)", flush=True)

total = score_rows(predictions, ROWS)
raw_unsorted = sum(f["order_violations"] for f in per_fold.values())
print(f"TOTAL CV score={total['score']:.4f} mae={total['mae']:.4f} cov={total['coverage']:.3f} "
      f"width={total['width']:.3f} (сортировка тройки применена; неупорядоченных до неё: {raw_unsorted})")
Path(__file__).resolve().parent.joinpath("cv_lgb.json").write_text(
    json.dumps({"total": total, "per_fold": per_fold, "params": {**PARAMS_BASE, "rounds": ROUNDS},
                "raw_order_violations": raw_unsorted, "features": names}, indent=2) + "\n")
print("saved cv_lgb.json", f"{time.time() - t0:.0f}s")
