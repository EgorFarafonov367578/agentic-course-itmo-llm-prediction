"""Dev-проба LightGBM: обучение на фолдах {0,1,2,4}, валидация на фолде 3.

Фолд 3 выбран как валидационный (в полном CV у него худший скор 1.1254 у C0). Цель — быстрый
перебор гиперпараметров/признаков без полного 5-fold CV (~27 мин). Каждая конфигурация
обучает 3 бустера (alpha 0.1/0.5/0.9) на развёрнутых ответах с весом 1/k. Сохраняет
dev-OOF (в log1p) лучшей конфигурации для калибровки ширины интервала (calibrate.py).
Запуск harness-venv python.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_group_table, load_rows, score_rows  # noqa: E402
from features import row_features  # noqa: E402

ROWS = load_rows()
HERE = Path(__file__).resolve().parent
LR_PROBA = np.load(HERE / "lr_proba_all.npy")
LR_CLASSES = json.loads((HERE / "recon_source_lr.json").read_text())["classes"]
DEV_FOLD = 3
t0 = time.time()

models = sorted({r["model"] for r in ROWS})
model_code = {m: i for i, m in enumerate(models)}
feature_rows = []
for i, r in enumerate(ROWS):
    feats = row_features(r["prompt"], r["model"], r["input_tokens"])
    feats.pop("model")
    feats.update({f"src_{c}": float(LR_PROBA[i][j]) for j, c in enumerate(LR_CLASSES)})
    feature_rows.append(feats)
base_names = sorted(feature_rows[0])

# Групповая таблица (модель × предсказанный источник) как признаки: строится на train-фолдах,
# ключ — argmax OOF-вероятностей строки (никаких утечек целевой величины: длина не участвует).
pred_source = [LR_CLASSES[int(np.argmax(LR_PROBA[i]))] for i in range(len(ROWS))]

train_folds = {0, 1, 2, 4}
src_of = {r["id"]: pred_source[i] for i, r in enumerate(ROWS)}
table = build_group_table([r for r in ROWS if r["fold"] in train_folds],
                          lambda r: (r["model"], src_of[r["id"]]))
model_table = build_group_table([r for r in ROWS if r["fold"] in train_folds], lambda r: r["model"])
glob = build_group_table([r for r in ROWS if r["fold"] in train_folds], lambda r: "*")["*"]


def table_triple(row: dict) -> tuple[float, float, float]:
    return table.get((row["model"], src_of[row["id"]])) or model_table.get(row["model"]) or glob


for i, r in enumerate(ROWS):
    lo, pred, hi = table_triple(r)
    feature_rows[i]["g_lo"], feature_rows[i]["g_pred"], feature_rows[i]["g_hi"] = lo, pred, hi
full_names = base_names + ["g_lo", "g_pred", "g_hi"]

X_full = np.array([[f[k] for k in full_names] + [float(model_code[r["model"]])]
                   for f, r in zip(feature_rows, ROWS)], dtype=np.float32)
X_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                   for f, r in zip(feature_rows, ROWS)], dtype=np.float32)
print(f"features built: base={X_base.shape[1]} full={X_full.shape[1]}, {time.time() - t0:.0f}s", flush=True)

folds = np.array([r["fold"] for r in ROWS])
row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64) for i, r in enumerate(ROWS)])
y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in ROWS])
w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"])) for r in ROWS])

tr = folds[row_idx] != DEV_FOLD
te_rows = np.where(folds == DEV_FOLD)[0]
dev_rows = [r for r in ROWS if r["fold"] == DEV_FOLD]

CONFIGS = {
    "C1_800_lr03": dict(X="base", learning_rate=0.03, num_boost_round=800),
    "C2_800_lr03_lv127": dict(X="base", learning_rate=0.03, num_boost_round=800, num_leaves=127,
                              min_data_in_leaf=100),
    "C3_800_lr03_nosub": dict(X="base", learning_rate=0.03, num_boost_round=800,
                              feature_fraction=1.0, bagging_fraction=1.0, bagging_freq=0),
    "C4_800_lr03_groups": dict(X="full", learning_rate=0.03, num_boost_round=800),
    "C5_1500_lr02_groups": dict(X="full", learning_rate=0.02, num_boost_round=1500),
}
PARAMS_BASE = dict(objective="quantile", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                   feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                   num_threads=4, verbose=-1, seed=17)

results = {}
for name, cfg in CONFIGS.items():
    X = X_full if cfg["X"] == "full" else X_base
    names = (full_names if cfg["X"] == "full" else base_names) + ["model_code"]
    X_exp = X[row_idx]
    dtrain = lgb.Dataset(X_exp[tr], label=y_all[tr], weight=w_all[tr],
                         feature_name=names, categorical_feature=["model_code"],
                         free_raw_data=False)
    params = {**PARAMS_BASE, **{k: v for k, v in cfg.items()
                                if k not in ("X", "num_boost_round")}}
    rounds = cfg.get("num_boost_round", 400)
    pred = np.zeros((len(te_rows), 3))
    tc = time.time()
    for a, alpha in enumerate((0.1, 0.5, 0.9)):
        booster = lgb.train({**params, "alpha": alpha}, dtrain, num_boost_round=rounds)
        pred[:, a] = booster.predict(X[te_rows])
    pred.sort(axis=1)
    predictions = {}
    for j, i in enumerate(te_rows):
        p, lo, hi = np.expm1(pred[j, 1]), np.expm1(pred[j, 0]), np.expm1(pred[j, 2])
        predictions[ROWS[i]["id"]] = (float(p), float(lo), float(hi))
    fm = score_rows(predictions, dev_rows)
    results[name] = {"metrics": fm, "config": cfg, "params": params, "rounds": rounds}
    np.save(HERE / f"probe_dev_oof_{name}.npy", pred)
    print(f"{name}: score={fm['score']:.4f} mae={fm['mae']:.4f} cov={fm['coverage']:.3f} "
          f"width={fm['width']:.3f} ({time.time() - tc:.0f}s)", flush=True)

HERE.joinpath("probe_lgb.json").write_text(json.dumps(results, indent=2) + "\n")
print(f"done {time.time() - t0:.0f}s")
