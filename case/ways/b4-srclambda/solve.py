"""b4-srclambda: b3-lgbsvd с пер-источниковой λ-калибровкой по терцилям длины.

Протокол немодельного runner: stdin — {"input": "<JSON батча>", ...}, stdout —
{"answer": "<JSON {id: {pred, lo, hi}}>"} (в токенах). Предсказание строки зависит
только от её собственного входа.

Отличие от b3: вместо глобальной пары (λ_lo, λ_hi) интервал расширяется
λ(x) = Σ_s p_s(x)·λ[s, b(x)], где p_s(x) — вероятности источника из TF-IDF+LR,
b(x) — терциль предсказанной медианы (границы из params.json). Мотивация: условная
ширина ответа различается по источникам (кодовые ~1.15–1.4, чатовые ~1.7–2.0) и по
длине ответа; честный family-CV калибровки — 0.9815 против 0.9917 у глобальной λ.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "params.json").read_text())
CLASSES = PARAMS["classes"]
MODELS = {m: i for i, m in enumerate(PARAMS["models"])}
LAM_LO = np.asarray(PARAMS["lam_lo_table"], dtype=np.float64)  # [source, bucket]
LAM_HI = np.asarray(PARAMS["lam_hi_table"], dtype=np.float64)
EDGES = np.asarray(PARAMS["bucket_edges"], dtype=np.float64)  # tercile edges log1p
VOCAB = json.loads((HERE / "vocab.json").read_text())
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")
COMPONENTS = np.load(HERE / "svd_components.npy")
BOOSTERS = {name: lgb.Booster(model_file=str(HERE / f"model_{name}.txt"))
            for name in ("lo", "pred", "hi")}
VOCAB_INDEX = {term: i for i, term in enumerate(VOCAB)}


def predict_batch(rows: list[dict]) -> dict[str, dict[str, float]]:
    tfidf = runtime.batch_tfidf([r["prompt"] for r in rows], VOCAB_INDEX, IDF)
    X_text = runtime.sparse_rows(tfidf, len(rows), len(VOCAB))
    probas = runtime.source_probas(X_text, COEF, INTERCEPT)
    svd = runtime.svd_project(X_text, COMPONENTS).astype(np.float32)
    feature_rows = []
    for i, row in enumerate(rows):
        feats = runtime.row_features(row["prompt"], row["model"], row["input_tokens"])
        feats.pop("model")
        feats.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(CLASSES)})
        feature_rows.append(feats)
    base_names = sorted(feature_rows[0])
    assert base_names + ["model_code"] + [f"svd{i}" for i in range(svd.shape[1])] == \
        PARAMS["feature_names"], "расхождение порядка признаков с params.json"
    X = np.concatenate([
        np.array([[f[k] for k in base_names]
                  + [float(MODELS.get(r["model"], 0))]
                  for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32),
        svd], axis=1)
    triples = np.column_stack([BOOSTERS[name].predict(X) for name in ("lo", "pred", "hi")])
    triples.sort(axis=1)
    bucket = np.searchsorted(EDGES, triples[:, 1], side="right")  # 0..2 по терцилям pred
    pick = np.arange(len(rows))
    lam_lo = (probas @ LAM_LO)[pick, bucket]
    lam_hi = (probas @ LAM_HI)[pick, bucket]
    triples[:, 0] = triples[:, 1] - lam_lo * (triples[:, 1] - triples[:, 0])
    triples[:, 2] = triples[:, 1] + lam_hi * (triples[:, 2] - triples[:, 1])
    answer = {}
    for i, row in enumerate(rows):
        lo, pred, hi = (max(0.0, float(np.expm1(v))) for v in triples[i])
        answer[row["id"]] = {"pred": pred, "lo": lo, "hi": hi}
    return answer


def main() -> None:
    rows = json.loads(json.load(sys.stdin)["input"])["rows"]
    answer = predict_batch(rows)
    json.dump({"answer": json.dumps(answer, separators=(",", ":"))}, sys.stdout)


if __name__ == "__main__":
    main()
