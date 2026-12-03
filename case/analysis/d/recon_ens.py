"""Разведка D (d5-гипотеза): ансамбль LGB-конфигов на kNN-признаках (2-way).

Механизм: у B ансамбль 3 конфигураций бустеров дал −0.0119 к одиночному LGB
(b4 0.9818 -> b5 0.9699); источники ошибок конфигов декоррелированы (раунды/lr).
Гипотеза: тот же эффект поверх d4 — LGB+kNNfeats ансамблем D1+D3 (оба SVD100,
6 бустеров, +9 МБ пакета) даёт >=0.005 к CV 0.89752.

Честно: kNN-признаки — OOF из чужих фолдов (oof_knn_feats_2way.npy); TF-IDF+SVD
и каждый конфиг в фолде — на 4 фолдах; среднее OOF-троек конфигов -> бленд w=0.2
с kNN -> честная покфолдная λ. Контроль: одиночный D1 воспроизводит
oof_lgb_knnfeat_2way.npy (тот же seed/конфиг).

Запуск (harness-venv, 4 потока, один тяжёлый процесс):
  .../.venv/bin/python cases/ar09/analysis/d/recon_ens.py [--configs D1,D3]
"""
from __future__ import annotations

import argparse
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
from common_d import B_AN, HERE, load_cache, score_triples  # noqa: E402
from features import row_features  # noqa: E402
from recon_knnfeat import N_SVD, VECTORIZER_KWARGS  # noqa: E402
from recon_knnfeat2 import src_bucket_lambda  # noqa: E402
from recon_lambda import make_flat  # noqa: E402

BASE_PARAMS = dict(objective="quantile", alpha=0.0, learning_rate=0.05, num_leaves=63,
                   min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.8,
                   bagging_freq=1, num_threads=4, verbose=-1, seed=17)
CONFIGS = {
    "D1": {"rounds": 400},
    "D3": {"rounds": 800, "learning_rate": 0.03},
    "D2": {"rounds": 400, "min_data_in_leaf": 200},
}
W_BLEND = 0.20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="D1,D3")
    args = parser.parse_args()
    config_names = args.configs.split(",")

    t0 = time.time()
    cache = load_cache()
    rows = cache["rows"]
    folds = np.array([r["fold"] for r in rows])
    sources = json.loads((B_AN / "recon_source_lr.json").read_text())["classes"]
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
    probas = np.load(B_AN / "lr_proba_all.npy")
    flat = make_flat(rows)

    feats = np.load(HERE / "oof_knn_feats_2way.npy")
    knn = feats[:, :3].copy()

    models_list = cache["models"]
    model_code = {m: i for i, m in enumerate(models_list)}
    train_path = Path("/home/egor/study/agents/project/arena-main/cases/ar09/dataset"
                      "/data/castillo.train.jsonl")
    texts_by_pid = {}
    with train_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            texts_by_pid.setdefault(rec["meta"]["prompt_id"], rec["input"]["prompt"])
    texts_rows = [texts_by_pid[r["prompt_id"]] for r in rows]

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
    print(f"features: {x_base.shape[1]} ({time.time() - t0:.0f}s)", flush=True)

    oofs = {}
    if "D1" in config_names:
        # D1 — это конфиг сохранённого OOF (тот же seed/params/rounds): берём с диска.
        oofs["D1"] = np.load(HERE / "oof_lgb_knnfeat_2way.npy")
        fm = score_triples(oofs["D1"], rows)
        print(f"[D1 reused] raw CV={fm['score']:.5f} mae={fm['mae']:.5f}", flush=True)
        config_names = [c for c in config_names if c != "D1"]
    for cname in config_names:
        cfg = CONFIGS[cname]
        params = {**BASE_PARAMS, **{k: v for k, v in cfg.items() if k != "rounds"}}
        rounds = int(cfg.get("rounds", 400))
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
                booster = lgb.train({**params, "alpha": alpha}, dtrain, num_boost_round=rounds)
                pred[:, a] = booster.predict(x[te_rows])
            pred.sort(axis=1)
            oof[te_rows] = pred
        fm = score_triples(oof, rows)
        oofs[cname] = oof
        np.save(HERE / f"oof_ens_{cname}_2way.npy", oof)
        print(f"[{cname}] raw CV={fm['score']:.5f} mae={fm['mae']:.5f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    # контроль D1 против сохранённого OOF
    if "D1" in oofs:
        ref = np.load(HERE / "oof_lgb_knnfeat_2way.npy")
        print(f"D1 vs saved OOF max|diff|={np.abs(oofs['D1'] - ref).max():.2e}", flush=True)

    ens = np.mean([oofs[c] for c in (["D1"] if "D1" in oofs else []) + config_names], axis=0)
    ens_fm = score_triples(ens, rows)
    print(f"ENSEMBLE({'+'.join(config_names)}) raw CV={ens_fm['score']:.5f} "
          f"mae={ens_fm['mae']:.5f}", flush=True)

    # λ на ансамбле-одиночке
    cal_single = src_bucket_lambda(ens, folds, probas, true_s, sources, flat)
    single = score_triples(cal_single, rows)
    print(f"ENS + λ CV={single['score']:.5f} mae={single['mae']:.5f} "
          f"cov={single['coverage']:.3f} width={single['width']:.3f}", flush=True)

    # бленд с kNN (w=0.2) + λ
    tri = W_BLEND * knn + (1.0 - W_BLEND) * ens
    tri.sort(axis=1)
    raw = score_triples(tri, rows)
    cal = src_bucket_lambda(tri, folds, probas, true_s, sources, flat)
    fm = score_triples(cal, rows)
    print(f"ENS blend w={W_BLEND}: raw={raw['score']:.5f} cal={fm['score']:.5f} "
          f"mae={fm['mae']:.5f} cov={fm['coverage']:.3f} width={fm['width']:.3f}", flush=True)

    out = {"configs": list(oofs), "w_blend": W_BLEND,
           "per_config": {c: {k: round(v, 5) for k, v in score_triples(oofs[c], rows).items()}
                          for c in oofs},
           "ens_raw": {k: round(v, 5) for k, v in ens_fm.items()},
           "ens_lambda": {k: round(v, 5) for k, v in single.items()},
           "ens_blend_lambda": {k: round(v, 5) for k, v in fm.items()},
           "seconds": time.time() - t0}
    (HERE / "recon_ens.json").write_text(json.dumps(out, indent=2))
    print(f"saved recon_ens.json ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
