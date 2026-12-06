"""Пересчёт артефактов b4-srclambda из train: b3-конвейер + пер-источниковая λ.

Схема (обучение на train разрешено условиями кейса; meta источника доступен только на train):

1) TF-IDF (уни+биграммы, sublinear tf, min_df=3, max 300k) + LogisticRegression(C=10)
   — классификатор источника по тексту; на решении источник не передаётся, выводится из текста.
2) Кросс-фитинг источника по 5 family-фолдам (fold = sha256("ar09-c1-cv:"+family)%5):
   вероятности train-строк вне своего фолда — режим признаков совпадает с inference.
3) TruncatedSVD(100) над TF-IDF — LSA-признаки текста.
4) Честный внутренний 5-fold CV LightGBM quantile (alpha 0.1/0.5/0.9, log1p, веса 1/k,
   конфиг D1: lr 0.05, 400 раундов, leaves 63, min_data_in_leaf 400, ff 0.9, bag 0.8).
5) Калибровка интервалов: λ(x) = Σ_s p_s(x)·λ[s, b(x)], где λ[s, b] — своя пара
   (λ_lo, λ_hi) для ячейки «источник × терциль предсказанной медианы» (границы терцилей —
   по OOF-median строк обучения), p_s(x) — вероятности источника. Честная оценка — покфолдная:
   таблица для фолда f обучается на OOF чужих фолдов. Продакшн-таблица — по всем OOF.
   Ячейки <300 строк получают λ источника (среднее по доступным терцилям) — как в пробе.
6) Финальные 3 бустера на всём train -> model_{lo,pred,hi}.txt; таблицы λ и метрики
   внутреннего CV -> params.json.

harness-venv/bin/python cases/ar09/ways/b4-srclambda/fit.py \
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
N_BUCKETS = 3
MIN_CELL = 300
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
    true_s = np.array([sources.index(r["source"]) for r in rows], dtype=np.int64)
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
    assert classes == sources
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

    # 5. Калибровка λ: таблицы «источник × терциль предсказанной медианы».
    n_rows_total = len(rows)

    def flat(rows_mask: np.ndarray):
        """Развёрнутые ответы строк rows_mask: (y, w, локальный индекс по выбранным)."""
        idx = np.where(rows_mask)[0]
        y = np.concatenate([np.log1p(np.array(rows[i]["outputs"], dtype=np.float64))
                            for i in idx])
        w = np.concatenate([np.full(len(rows[i]["outputs"]), 1.0 / len(rows[i]["outputs"]))
                            for i in idx])
        local = np.concatenate([np.full(len(rows[i]["outputs"]), j, dtype=np.int64)
                                for j, i in enumerate(idx)])
        return idx, y, w, local

    def fit_side(tr_rows: np.ndarray, bucket_of: np.ndarray, side: str) -> np.ndarray:
        boundary_col = 0 if side == "lo" else 2
        q = 0.1 if side == "lo" else 0.9
        q2 = 0.9 if side == "lo" else 0.1
        lams = np.full((len(sources), N_BUCKETS), np.nan)
        for s in range(len(sources)):
            for b in range(N_BUCKETS):
                g = tr_rows[(true_s[tr_rows] == s) & (bucket_of[tr_rows] == b)]
                if len(g) < MIN_CELL:
                    continue
                idx, y, w, local = flat(np.isin(np.arange(n_rows_total), g))
                pred = oof[idx, 1]
                boundary = oof[idx, boundary_col]
                best_lam, best_val = None, None
                for cand in GRID:
                    v = pred + cand * (boundary - pred)
                    val = float(np.sum(w * np.maximum(q * (y - v[local]), -q2 * (y - v[local]))))
                    if best_val is None or val < best_val:
                        best_lam, best_val = float(cand), val
                lams[s, b] = best_lam
        for lams_side in (lams,):
            for s in range(len(sources)):
                ok = ~np.isnan(lams_side[s])
                if ok.any() and not ok.all():
                    lams_side[s] = np.where(ok, lams_side[s], float(np.mean(lams_side[s][ok])))
        nan_rows = np.isnan(lams[:, 0])
        if nan_rows.any():
            lams[nan_rows] = np.nanmean(lams, axis=0)
        assert not np.isnan(lams).any()
        return lams

    def calibrate(te_rows: np.ndarray, lam_lo: np.ndarray, lam_hi: np.ndarray,
                  edges: np.ndarray) -> np.ndarray:
        bucket = np.searchsorted(edges, oof[:, 1], side="right")
        out = oof.copy()
        pick = np.arange(n_rows_total)
        row_lo = (probas @ lam_lo)[pick, bucket]
        row_hi = (probas @ lam_hi)[pick, bucket]
        out[:, 0] = out[:, 1] - row_lo * (out[:, 1] - out[:, 0])
        out[:, 2] = out[:, 1] + row_hi * (out[:, 2] - out[:, 1])
        return out[te_rows]

    cal_folds = {}
    for fold in range(5):
        te = folds == fold
        tr = np.where(~te)[0]
        edges = np.quantile(oof[tr, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
        bucket_of = np.searchsorted(edges, oof[:, 1], side="right")
        lam_lo = fit_side(tr, bucket_of, "lo")
        lam_hi = fit_side(tr, bucket_of, "hi")
        fm = score_metrics(calibrate(np.where(te)[0], lam_lo, lam_hi, edges),
                           [rows[i] for i in np.where(te)[0]])
        cal_folds[fold] = {**fm, "edges": [float(e) for e in edges],
                           "lam_lo": lam_lo.tolist(), "lam_hi": lam_hi.tolist()}
        print(f"fold {fold}: src-bucket calibrated score={fm['score']:.4f} "
              f"cov={fm['coverage']:.3f} width={fm['width']:.3f} ({time.time() - t0:.0f}s)",
              flush=True)
    cal_all = np.zeros_like(oof)
    for f in range(5):
        te = folds == f
        c = cal_folds[f]
        cal_all[te] = calibrate(np.where(te)[0], np.array(c["lam_lo"]),
                                np.array(c["lam_hi"]), np.array(c["edges"]))
    cal_honest = score_metrics(cal_all, rows)
    expected = sum(cf["score"] * cf["rows"] for cf in cal_folds.values()) / len(rows)
    assert abs(cal_honest["score"] - expected) < 1e-9, (cal_honest["score"], expected)
    print(f"internal CV: raw={raw_total['score']:.4f} | src-bucket calibrated honest "
          f"score={cal_honest['score']:.4f} mae={cal_honest['mae']:.4f} "
          f"cov={cal_honest['coverage']:.3f} width={cal_honest['width']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # Продакшн-таблица по всем OOF.
    all_rows = np.arange(n_rows_total)
    prod_edges = np.quantile(oof[:, 1], np.linspace(1.0 / N_BUCKETS, 1.0 - 1.0 / N_BUCKETS,
                                                    N_BUCKETS - 1))
    prod_bucket = np.searchsorted(prod_edges, oof[:, 1], side="right")
    prod_lo = fit_side(all_rows, prod_bucket, "lo")
    prod_hi = fit_side(all_rows, prod_bucket, "hi")

    # 6. Финальные модели: SVD на всём train, 3 бустера на всём train.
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

    # 7. Артефакты.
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
        "bucket_edges": [float(e) for e in prod_edges],
        "lam_lo_table": prod_lo.tolist(),
        "lam_hi_table": prod_hi.tolist(),
        "lgb_params": {**LGB_PARAMS, "rounds": ROUNDS},
        "svd_components": N_SVD,
        "classifier_in_sample_accuracy": in_sample,
        "classifier_cross_fit_accuracy": oof_acc,
        "internal_cv": {"raw": {"total": raw_total, "per_fold": per_fold},
                        "calibrated_honest_per_fold": {"total": cal_honest,
                                                       "per_fold": cal_folds}},
    }
    (HERE / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    print(f"params.json saved, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
