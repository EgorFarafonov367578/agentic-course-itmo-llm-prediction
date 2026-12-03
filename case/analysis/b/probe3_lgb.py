"""Dev-проба 3: LSA-признаки (truncated SVD над TF-IDF) + лучший конфиг C0b_min400.

Гипотеза: сжатое лексическое представление промпта (SVD-компоненты) даёт деревьям
признаки похожести запросов без kNN и эмбеддингов — это табличная альтернатива
механизму направления C. SVD обучается на train-фолдах (без фолда 3), вероятности
источника — глобальные OOF (lr_proba_all.npy). Сохраняет dev-OOF для calibrate.py.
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
DEV_FOLD = 3
N_SVD = 100
t0 = time.time()

models = sorted({r["model"] for r in ROWS})
model_code = {m: i for i, m in enumerate(models)}
is_dev = np.array([r["fold"] == DEV_FOLD for r in ROWS])
prompts = [r["prompt"] for r in ROWS]

vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                      lowercase=True, strip_accents="unicode")
X_tr_text = vec.fit_transform([p for p, d in zip(prompts, is_dev) if not d])
X_dev_text = vec.transform([p for p, d in zip(prompts, is_dev) if d])
print(f"tfidf: train {X_tr_text.shape}, dev {X_dev_text.shape}, {time.time() - t0:.0f}s", flush=True)
svd = TruncatedSVD(n_components=N_SVD, random_state=17)
svd.fit(X_tr_text)
Z_tr = svd.transform(X_tr_text)
Z_dev = svd.transform(X_dev_text)
print(f"svd: {N_SVD} comps, explained={svd.explained_variance_ratio_.sum():.3f}, "
      f"{time.time() - t0:.0f}s", flush=True)
svd_features = np.zeros((len(ROWS), N_SVD), dtype=np.float32)
svd_features[~is_dev] = Z_tr.astype(np.float32)
svd_features[is_dev] = Z_dev.astype(np.float32)

feature_rows = []
for i, r in enumerate(ROWS):
    feats = row_features(r["prompt"], r["model"], r["input_tokens"])
    feats.pop("model")
    feats.update({f"src_{c}": float(LR_PROBA[i][j]) for j, c in enumerate(LR_CLASSES)})
    feature_rows.append(feats)
base_names = sorted(feature_rows[0])
X = np.concatenate([
    np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
              for f, r in zip(feature_rows, ROWS)], dtype=np.float32),
    svd_features], axis=1)
names = base_names + ["model_code"] + [f"svd{i}" for i in range(N_SVD)]
print(f"features: {X.shape[1]}, {time.time() - t0:.0f}s", flush=True)

folds = np.array([r["fold"] for r in ROWS])
row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64) for i, r in enumerate(ROWS)])
y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])
tr = folds[row_idx] != DEV_FOLD
te_rows = np.where(folds == DEV_FOLD)[0]
dev_rows = [r for r in ROWS if r["fold"] == DEV_FOLD]

CONFIGS = {
    "D1_svd100_min400": dict(learning_rate=0.05, num_boost_round=400, min_data_in_leaf=400),
    "D2_svd100_min200": dict(learning_rate=0.05, num_boost_round=400),
    "D3_svd100_800lr03": dict(learning_rate=0.03, num_boost_round=800),
}
PARAMS_BASE = dict(objective="quantile", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                   feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                   num_threads=4, verbose=-1, seed=17)

results = {}
for name, cfg in CONFIGS.items():
    X_exp = X[row_idx]
    dtrain = lgb.Dataset(X_exp[tr], label=y_all[tr], weight=w_all[tr],
                         feature_name=names, categorical_feature=["model_code"],
                         free_raw_data=False)
    params = {**PARAMS_BASE, **{k: v for k, v in cfg.items() if k != "num_boost_round"}}
    rounds = cfg["num_boost_round"]
    pred = np.zeros((len(te_rows), 3))
    tc = time.time()
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**params, "alpha": alpha}, dtrain, num_boost_round=rounds)
        pred[:, a] = booster.predict(X[te_rows])
    pred.sort(axis=1)
    predictions = {}
    for j, i in enumerate(te_rows):
        predictions[ROWS[i]["id"]] = (float(np.expm1(pred[j, 1])), float(np.expm1(pred[j, 0])),
                                      float(np.expm1(pred[j, 2])))
    fm = score_rows(predictions, dev_rows)
    results[name] = {"metrics": fm, "config": cfg, "params": params, "svd": N_SVD}
    np.save(HERE / f"probe_dev_oof_{name}.npy", pred)
    print(f"{name}: score={fm['score']:.4f} mae={fm['mae']:.4f} cov={fm['coverage']:.3f} "
          f"width={fm['width']:.3f} ({time.time() - tc:.0f}s)", flush=True)

HERE.joinpath("probe3_lgb.json").write_text(json.dumps(results, indent=2) + "\n")
print(f"done {time.time() - t0:.0f}s")
