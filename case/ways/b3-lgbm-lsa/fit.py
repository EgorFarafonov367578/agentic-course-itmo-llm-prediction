"""Пересчёт артефактов b3-lgbm-lsa из train: текстовые конвейеры + LightGBM quantile + λ.

Схема (обучение на train разрешено условиями кейса; meta источника доступен только на train):

1) TF-IDF (уни+биграммы, sublinear tf, min_df=3, max 300k) + LogisticRegression(C=10)
   — классификатор источника по тексту; на решении источник не передаётся, выводится из текста.
   Экспорт в чистые массивы: vocab.json, idf.npy, coef.npy, intercept.npy, classes.json.
2) Кросс-фитинг источника по 5 family-фолдам (fold = sha256("ar09-c1-cv:"+family)%5):
   5 классификаторов, вероятности для обучающих строк берутся вне своего фолда —
   признаки src_* на обучении совпадают по режиму с inference (новые семейства).
3) TruncatedSVD(100) над TF-IDF — LSA-признаки текста (обучается на всём train;
   в честном внутреннем CV ниже — только на своих 4 фолдах).
4) Честный внутренний 5-fold CV LightGBM quantile (alpha 0.1/0.5/0.9, log1p, веса 1/k,
   конфиг D1: lr 0.05, 400 раундов, leaves 63, min_data_in_leaf 400, ff 0.9, bag 0.8):
   OOF-тройки всех строк -> калибровка λ: lo'=pred-λ_lo(pred-lo), hi'=pred+λ_hi(hi-pred),
   λ подбирается покомпонентно (pinball-части разделимы) минимизацией метрики на OOF.
5) Финальные 3 бустера на всём train -> model_{lo,pred,hi}.txt; λ и метрики внутреннего
   CV -> params.json.

harness-venv/bin/python cases/ar09/ways/b3-lgbm-lsa/fit.py \
    --train /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

HERE = Path(__file__).resolve().parent
N_SVD = 100
GRID = np.round(np.arange(0.8, 2.65, 0.05), 3)
LGB_PARAMS = dict(objective="quantile", alpha=0.0, learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, num_threads=4, verbose=-1, seed=17)
ROUNDS = 400
VECTORIZER_KWARGS = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                         lowercase=True, strip_accents="unicode")


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def score_metrics(oof: np.ndarray, rows: list[dict]) -> dict:
    """Метрики метрики (score/mae/coverage/width) по тройкам в log1p."""
    loss_sum = mae_sum = cov_sum = width_sum = 0.0
    for i, row in enumerate(rows):
        ys = [math.log1p(v) for v in row["outputs"]]
        lo, p, hi = oof[i]
        loss = 2.0 * math.fsum(
            max(0.5 * (y - p), -0.5 * (y - p)) + max(0.1 * (y - lo), -0.9 * (y - lo))
            + max(0.9 * (y - hi), -0.1 * (y - hi)) for y in ys) / len(ys)
        mae = math.fsum(abs(y - p) for y in ys) / len(ys)
        cov = sum(lo <= y <= hi for y in ys) / len(ys)
        loss_sum += loss
        mae_sum += mae
        cov_sum += cov
        width_sum += hi - lo
    n = len(rows)
    return {"score": loss_sum / n, "mae": mae_sum / n, "coverage": cov_sum / n,
            "width": width_sum / n, "rows": n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    arguments = parser.parse_args()
    t0 = time.time()

    rows = []
    with arguments.train.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append({
                "model": record["input"]["model"],
                "prompt": record["input"]["prompt"],
                "input_tokens": record["input"]["input_tokens"],
                "outputs": record["reference"]["output_tokens"],
                "source": record["meta"]["source"],
                "family": record["meta"]["family"],
                "fold": fold_of_family(record["meta"]["family"]),
            })
    prompts = [r["prompt"] for r in rows]
    folds = np.array([r["fold"] for r in rows])
    models = sorted({r["model"] for r in rows})
    model_code = {m: i for i, m in enumerate(models)}
    sources = sorted({r["source"] for r in rows})
    print(f"rows={len(rows)} models={len(models)} sources={len(sources)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 1. Глобальный TF-IDF + классификатор источника (для inference).
    vec = TfidfVectorizer(**VECTORIZER_KWARGS)
    M = vec.fit_transform(prompts)
    vocab_index = dict(vec.vocabulary_)
    index_to_term = {i: t for t, i in vocab_index.items()}
    vocab_list = [index_to_term[i] for i in range(len(index_to_term))]
    idf = np.asarray(vec.idf_, dtype=np.float64)
    clf = LogisticRegression(C=10.0, max_iter=2000)
    clf.fit(M, [r["source"] for r in rows])
    classes = list(clf.classes_)
    coef = np.asarray(clf.coef_, dtype=np.float64)
    intercept = np.asarray(clf.intercept_, dtype=np.float64)
    in_sample = clf.score(M, [r["source"] for r in rows])
    print(f"classifier: vocab={len(vocab_list)} in_sample_accuracy={in_sample:.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 2. Кросс-фитинг источника: вероятности вне своего фолда (режим новых семейств).
    probas = np.zeros((len(rows), len(classes)))
    for fold in range(5):
        tr = np.where(folds != fold)[0]
        te = np.where(folds == fold)[0]
        vec_f = TfidfVectorizer(**VECTORIZER_KWARGS)
        X_f = vec_f.fit_transform([prompts[i] for i in tr])
        clf_f = LogisticRegression(C=10.0, max_iter=2000)
        clf_f.fit(X_f, [rows[i]["source"] for i in tr])
        assert list(clf_f.classes_) == classes
        probas[te] = clf_f.predict_proba(vec_f.transform([prompts[i] for i in te]))
    oof_acc = float(np.mean([classes[int(np.argmax(probas[i]))] == rows[i]["source"]
                             for i in range(len(rows))]))
    print(f"source cross-fit accuracy={oof_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # 3. Базовые признаки строк (тот же код, что в solve.py).
    feature_rows = []
    for i, r in enumerate(rows):
        feats = runtime.row_features(r["prompt"], r["model"], r["input_tokens"])
        feats.pop("model")
        feats.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(classes)})
        feature_rows.append(feats)
    base_names = sorted(feature_rows[0])
    X_base = np.array([[f[k] for k in base_names] + [float(model_code[r["model"]])]
                       for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32)
    names = base_names + ["model_code"]
    print(f"base features: {X_base.shape[1]} ({time.time() - t0:.0f}s)", flush=True)

    row_idx = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                              for i, r in enumerate(rows)])
    y_all = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in rows])
    w_all = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"]))
                            for r in rows])

    # 4. Честный внутренний CV: в каждом фолде TF-IDF+SVD только на 4 фолдах.
    oof = np.zeros((len(rows), 3), dtype=np.float64)
    per_fold = {}
    for fold in range(5):
        tr_rows = np.where(folds != fold)[0]
        te_rows = np.where(folds == fold)[0]
        vec_f = TfidfVectorizer(**VECTORIZER_KWARGS)
        X_tr_text = vec_f.fit_transform([prompts[i] for i in tr_rows])
        svd_f = TruncatedSVD(n_components=N_SVD, random_state=17)
        Z_tr = svd_f.fit_transform(X_tr_text)
        Z_te = svd_f.transform(vec_f.transform([prompts[i] for i in te_rows]))
        Z = np.zeros((len(rows), N_SVD), dtype=np.float32)
        Z[tr_rows] = Z_tr.astype(np.float32)
        Z[te_rows] = Z_te.astype(np.float32)
        X = np.concatenate([X_base, Z], axis=1)
        fold_names = names + [f"svd{i}" for i in range(N_SVD)]
        tr_exp = folds[row_idx] != fold
        dtrain = lgb.Dataset(X[row_idx][tr_exp], label=y_all[tr_exp],
                             weight=w_all[tr_exp], feature_name=fold_names,
                             categorical_feature=["model_code"], free_raw_data=False)
        pred = np.zeros((len(te_rows), 3))
        for a, alpha in enumerate((0.1, 0.5, 0.9)):
            booster = lgb.train({**LGB_PARAMS, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
            pred[:, a] = booster.predict(X[te_rows])
        pred.sort(axis=1)
        oof[te_rows] = pred
        fm = score_metrics(pred, [rows[i] for i in te_rows])
        per_fold[fold] = fm
        print(f"fold {fold}: raw score={fm['score']:.4f} mae={fm['mae']:.4f} "
              f"cov={fm['coverage']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    raw_total = score_metrics(oof, rows)

    # Калибровка λ на OOF: покомпонентные 1-D переборы (разделимость pinball-частей).
    y_flat = np.concatenate([np.log1p(np.array(r["outputs"], dtype=np.float64)) for r in rows])
    w_flat = np.concatenate([np.full(len(r["outputs"]), 1.0 / len(r["outputs"]))
                             for r in rows])
    local = np.concatenate([np.full(len(r["outputs"]), i, dtype=np.int64)
                            for i, r in enumerate(rows)])
    out_mask = np.ones(len(y_flat), dtype=bool)

    def pick_lambda(side: str, mask: np.ndarray) -> float:
        """λ по строкам mask (булев маска по строкам); pinball-сумма по их ответам."""
        best_value, best_lam = None, None
        for lam in GRID:
            if side == "lo":
                cand = oof[:, 1] - lam * (oof[:, 1] - oof[:, 0])
                u = y_flat[mask[local]] - cand[local][mask[local]]
                value = float(np.sum(w_flat[mask[local]] * np.maximum(0.1 * u, -0.9 * u)))
            else:
                cand = oof[:, 1] + lam * (oof[:, 2] - oof[:, 1])
                u = y_flat[mask[local]] - cand[local][mask[local]]
                value = float(np.sum(w_flat[mask[local]] * np.maximum(0.9 * u, -0.1 * u)))
            if best_value is None or value < best_value:
                best_value, best_lam = value, float(lam)
        return best_lam

    def apply_lambda(triples: np.ndarray, lam_lo: float, lam_hi: float) -> np.ndarray:
        out = triples.copy()
        out[:, 0] = triples[:, 1] - lam_lo * (triples[:, 1] - triples[:, 0])
        out[:, 2] = triples[:, 1] + lam_hi * (triples[:, 2] - triples[:, 1])
        return out

    lam_lo, lam_hi = pick_lambda("lo", out_mask), pick_lambda("hi", out_mask)
    calibrated = apply_lambda(oof, lam_lo, lam_hi)
    cal_total = score_metrics(calibrated, rows)
    # Честная покфолдная оценка схемы «λ по чужим фолдам»: λ_f учит OOF остальных фолдов.
    cal_folds = {}
    for fold in range(5):
        te = folds == fold
        f_lo = pick_lambda("lo", ~te)
        f_hi = pick_lambda("hi", ~te)
        fm = score_metrics(apply_lambda(oof[te], f_lo, f_hi),
                           [rows[i] for i in np.where(te)[0]])
        cal_folds[fold] = {**fm, "lam_lo": f_lo, "lam_hi": f_hi}
    cal_all = np.zeros_like(oof)
    for f in range(5):
        te = folds == f
        cal_all[te] = apply_lambda(oof[te], cal_folds[f]["lam_lo"], cal_folds[f]["lam_hi"])
    cal_honest = score_metrics(cal_all, rows)
    # Агрегат обязан совпадать со средним покфолдных скор (та же сумма по тем же строкам);
    # расхождение означало бы баг пересборки cal_all (наблюдался в ранней версии fit.py).
    expected = sum(cf["score"] * cf["rows"] for cf in cal_folds.values()) / len(rows)
    assert abs(cal_honest["score"] - expected) < 1e-9, (cal_honest["score"], expected)
    print(f"internal CV: raw={raw_total['score']:.4f} | calibrated(λ на всех OOF) "
          f"λ=({lam_lo:.2f},{lam_hi:.2f}) score={cal_total['score']:.4f} | "
          f"calibrated(честные покфолдные λ) score={cal_honest['score']:.4f} "
          f"mae={cal_honest['mae']:.4f} cov={cal_honest['coverage']:.3f} "
          f"width={cal_honest['width']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    # 5. Финальные модели: SVD на всём train, 3 бустера на всём train.
    svd = TruncatedSVD(n_components=N_SVD, random_state=17)
    Z_full = svd.fit_transform(M).astype(np.float32)
    X_full = np.concatenate([X_base, Z_full], axis=1)
    dtrain = lgb.Dataset(X_full[row_idx], label=y_all, weight=w_all,
                         feature_name=names + [f"svd{i}" for i in range(N_SVD)],
                         categorical_feature=["model_code"], free_raw_data=False)
    for name, alpha in (("lo", 0.1), ("pred", 0.5), ("hi", 0.9)):
        booster = lgb.train({**LGB_PARAMS, "alpha": alpha}, dtrain, num_boost_round=ROUNDS)
        booster.save_model(str(HERE / f"model_{name}.txt"), num_iteration=ROUNDS)
    print(f"final boosters saved ({time.time() - t0:.0f}s)", flush=True)

    # 6. Артефакты.
    (HERE / "vocab.json").write_text(json.dumps(vocab_list, ensure_ascii=False))
    (HERE / "classes.json").write_text(json.dumps(classes, ensure_ascii=False))
    np.save(HERE / "idf.npy", idf)
    np.save(HERE / "coef.npy", coef)
    np.save(HERE / "intercept.npy", intercept)
    np.save(HERE / "svd_components.npy", svd.components_.astype(np.float32))
    params = {
        "source_train_file": str(arguments.train),
        "rows": len(rows),
        "models": models,
        "classes": classes,
        "feature_names": names + [f"svd{i}" for i in range(N_SVD)],
        "lam_lo": lam_lo,
        "lam_hi": lam_hi,
        "lgb_params": {**LGB_PARAMS, "rounds": ROUNDS},
        "svd_components": N_SVD,
        "classifier_in_sample_accuracy": in_sample,
        "classifier_cross_fit_accuracy": oof_acc,
        "internal_cv": {"raw": {"total": raw_total, "per_fold": per_fold},
                        "calibrated_total": cal_total,
                        "calibrated_honest_per_fold": {"total": cal_honest,
                                                       "per_fold": cal_folds}},
    }
    (HERE / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    print(f"params.json saved, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
