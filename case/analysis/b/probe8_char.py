"""Dev-проба 8: char_wb 3-5-грамм TF-IDF + SVD как дополнение к D1 (фолд 3).

Гипотеза: символьные n-граммы ловят форматирование и морфологию, которые словные
уни+биграммы теряют; добавка char-SVD100 к 170 признакам D1 улучшит медиану.
Контроль — D1/E_svd100 (dev score после калибровки 1.0040). Запуск harness-venv python.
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
DEV_FOLD = 3
t0 = time.time()

models = sorted({r["model"] for r in ROWS})
model_code = {m: i for i, m in enumerate(models)}
is_dev = np.array([r["fold"] == DEV_FOLD for r in ROWS])
prompts = [r["prompt"] for r in ROWS]

# Словный TF-IDF+SVD (как D1) — обучается на 4 фолдах.
vec_w = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                        lowercase=True, strip_accents="unicode")
X_tr_w = vec_w.fit_transform([p for p, d in zip(prompts, is_dev) if not d])
X_dev_w = vec_w.transform([p for p, d in zip(prompts, is_dev) if d])
svd_w = TruncatedSVD(n_components=100, random_state=17)
Z_tr_w = svd_w.fit_transform(X_tr_w)
Z_dev_w = svd_w.transform(X_dev_w)
print(f"word tfidf+SVD: {time.time() - t0:.0f}s", flush=True)

# Символьный TF-IDF+SVD — тоже только на 4 фолдах.
vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=300000,
                        lowercase=True)
X_tr_c = vec_c.fit_transform([p for p, d in zip(prompts, is_dev) if not d])
X_dev_c = vec_c.transform([p for p, d in zip(prompts, is_dev) if d])
svd_c = TruncatedSVD(n_components=100, random_state=17)
Z_tr_c = svd_c.fit_transform(X_tr_c)
Z_dev_c = svd_c.transform(X_dev_c)
print(f"char tfidf+SVD: {X_tr_c.shape} explained={svd_c.explained_variance_ratio_.sum():.3f} "
      f"({time.time() - t0:.0f}s)", flush=True)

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

folds = np.array([r["fold"] for r in ROWS])
row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64) for i, r in enumerate(ROWS)])
y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])
tr = folds[row_idx] != DEV_FOLD
te_rows = np.where(folds == DEV_FOLD)[0]
dev_rows = [r for r in ROWS if r["fold"] == DEV_FOLD]
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=63, min_data_in_leaf=400,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
              num_threads=4, verbose=-1, seed=17)

ZW = np.zeros((len(ROWS), 100), dtype=np.float32)
ZW[~is_dev] = Z_tr_w.astype(np.float32)
ZW[is_dev] = Z_dev_w.astype(np.float32)
ZC = np.zeros((len(ROWS), 100), dtype=np.float32)
ZC[~is_dev] = Z_tr_c.astype(np.float32)
ZC[is_dev] = Z_dev_c.astype(np.float32)

results = {}
for name, Z in (("F_char100", ZC), ("F_word_plus_char", np.concatenate([ZW, ZC], axis=1))):
    X = np.concatenate([X_base, Z], axis=1)
    fold_names = names + [f"z{i}" for i in range(Z.shape[1])]
    dtrain = lgb.Dataset(X[row_idx][tr], label=y_all[tr], weight=w_all[tr],
                         feature_name=fold_names, categorical_feature=["model_code"],
                         free_raw_data=False)
    pred = np.zeros((len(te_rows), 3))
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**PARAMS, "alpha": alpha}, dtrain, num_boost_round=400)
        pred[:, a] = booster.predict(X[te_rows])
    pred.sort(axis=1)
    predictions = {ROWS[i]["id"]: (float(np.expm1(pred[j, 1])), float(np.expm1(pred[j, 0])),
                                   float(np.expm1(pred[j, 2]))) for j, i in enumerate(te_rows)}
    fm = score_rows(predictions, dev_rows)
    results[name] = {"metrics": fm, "extra_features": Z.shape[1]}
    np.save(HERE / f"probe_dev_oof_{name}.npy", pred)
    print(f"{name}: raw score={fm['score']:.4f} mae={fm['mae']:.4f} cov={fm['coverage']:.3f} "
          f"width={fm['width']:.3f} ({time.time() - t0:.0f}s)", flush=True)

HERE.joinpath("probe8_char.json").write_text(json.dumps(results, indent=2) + "\n")
print("saved probe8_char.json")
