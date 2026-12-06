"""b5-lgbens: ансамбль трёх LightGBM-конфигураций + пер-источниковая λ-калибровка.

Протокол немодельного runner: stdin — {"input": "<JSON батча>", ...}, stdout —
{"answer": "<JSON {id: {pred, lo, hi}}>"} (в токенах). Предсказание строки зависит
только от её собственного входа.

Конфигурации (признаки те же, что у b3/b4: 70 базовых + вероятности источника +
model_code + LSA над TF-IDF):
- D1: SVD100, 400 раундов, lr 0.05;
- D3: SVD100, 800 раундов, lr 0.03;
- E200: SVD200, 400 раундов, lr 0.05.
Тройки конфигураций усредняются в log1p (до сортировки), сортируются, затем
интервал расширяется λ(x) = Σ_s p_s(x)·λ[s, b(x)] по терцилям предсказанной
медианы (таблицы и границы — params.json, как у b4).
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
EDGES = np.asarray(PARAMS["bucket_edges"], dtype=np.float64)
VOCAB = json.loads((HERE / "vocab.json").read_text())
IDF = np.load(HERE / "idf.npy")
COEF = np.load(HERE / "coef.npy")
INTERCEPT = np.load(HERE / "intercept.npy")
SVD = {n: np.load(HERE / f"svd_components_{n}.npy") for n in (100, 200)}
BOOSTERS = {(c, q): lgb.Booster(model_file=str(HERE / f"model_{c}_{q}.txt"))
            for c in PARAMS["configs"] for q in ("lo", "pred", "hi")}
VOCAB_INDEX = {term: i for i, term in enumerate(VOCAB)}


def predict_batch(rows: list[dict]) -> dict[str, dict[str, float]]:
    tfidf = runtime.batch_tfidf([r["prompt"] for r in rows], VOCAB_INDEX, IDF)
    X_text = runtime.sparse_rows(tfidf, len(rows), len(VOCAB))
    probas = runtime.source_probas(X_text, COEF, INTERCEPT)
    svd_proj = {n: runtime.svd_project(X_text, comp).astype(np.float32)
                for n, comp in SVD.items()}
    feature_rows = []
    for i, row in enumerate(rows):
        feats = runtime.row_features(row["prompt"], row["model"], row["input_tokens"])
        feats.pop("model")
        feats.update({f"src_{c}": float(probas[i][j]) for j, c in enumerate(CLASSES)})
        feature_rows.append(feats)
    base_names = sorted(feature_rows[0])
    assert base_names + ["model_code"] == PARAMS["feature_names"][:len(base_names) + 1], \
        "расхождение порядка признаков с params.json"
    X_base = np.array([[f[k] for k in base_names]
                       + [float(MODELS.get(r["model"], 0))]
                       for f, r in zip(feature_rows, rows, strict=True)], dtype=np.float32)
    triples = np.zeros((len(rows), 3))
    for cfg in PARAMS["configs"]:
        n_svd = PARAMS["config_svd"][cfg]
        X = np.concatenate([X_base, svd_proj[n_svd]], axis=1)
        cfg_pred = np.column_stack([BOOSTERS[(cfg, q)].predict(X)
                                    for q in ("lo", "pred", "hi")])
        triples += cfg_pred / len(PARAMS["configs"])
    triples.sort(axis=1)
    bucket = np.searchsorted(EDGES, triples[:, 1], side="right")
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
