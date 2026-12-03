"""Разведка направления C: парсинг train, фолды по семействам, проверка метрики на baseline.

Запуск (обычный python, stdlib): python3 cases/ar09/analysis/c/prepare.py
Читает /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl (только чтение),
пишет кэш cases/ar09/analysis/c/cache.json (компактные таблицы для последующих шагов).
"""
import hashlib
import json
import math
from pathlib import Path

TRAIN = Path("/home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl")
HERE = Path(__file__).resolve().parent


def fold_of(family_id: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family_id.encode()).hexdigest()[:8], 16) % 5


def pinball(q: float, u: float) -> float:
    return q * u if u >= 0 else (q - 1.0) * u


def score_row(pred: float, lo: float, hi: float, ys_log: list[float]) -> float:
    total = 0.0
    for y in ys_log:
        total += abs(y - pred) + 2.0 * pinball(0.1, y - lo) + 2.0 * pinball(0.9, y - hi)
    return total / len(ys_log)


def main() -> None:
    rows = []  # id, prompt_id, family, source, model, input_tokens, outputs, fold
    with TRAIN.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec["meta"]
            rows.append({
                "id": rec["id"],
                "prompt_id": meta["prompt_id"],
                "family": meta["family"],
                "source": meta["source"],
                "model": rec["input"]["model"],
                "input_tokens": rec["input"]["input_tokens"],
                "outputs": rec["reference"]["output_tokens"],
                "fold": fold_of(meta["family"]),
            })
    prompts = sorted({r["prompt_id"] for r in rows})
    models = sorted({r["model"] for r in rows})
    print(f"rows={len(rows)} prompts={len(prompts)} models={len(models)}")

    # Проверка: фолд зависит только от семейства; все строки одного семейства в одном фолде.
    fam_fold = {}
    for r in rows:
        if r["family"] in fam_fold:
            assert fam_fold[r["family"]] == r["fold"]
        fam_fold[r["family"]] = r["fold"]
    from collections import Counter
    print("rows per fold:", sorted(Counter(r["fold"] for r in rows).items()))
    print("families:", len(fam_fold))

    # Лог-ответы по строке.
    for r in rows:
        r["ys_log"] = [math.log1p(v) for v in r["outputs"]]

    # 1) Глобальные взвешенные квантили (как baseline) и score на всём train (in-sample).
    def wq(pairs, q):
        # pairs: [(value_log, weight)]
        pairs = sorted(pairs)
        total = sum(w for _, w in pairs)
        acc = 0.0
        for v, w in pairs:
            acc += w
            if acc >= q * total:
                return v
        return pairs[-1][0]

    pairs = [(y, 1.0 / len(r["outputs"])) for r in rows for y in r["ys_log"]]
    g = {q: wq(pairs, q) for q in (0.1, 0.5, 0.9)}
    print("global quantiles (tokens):", {q: round(math.expm1(v)) for q, v in g.items()})
    s = sum(score_row(g[0.5], g[0.1], g[0.9], r["ys_log"]) for r in rows) / len(rows)
    print(f"baseline global in-sample score={s:.4f} (ожидание ~1.509)")

    # 2) Per-model квантили, CV честно: модель-квантили считаются по фолдам != f.
    for mode in ("insample", "cv"):
        total = 0.0
        for f in range(5):
            pool = [r for r in rows if r["fold"] != f] if mode == "cv" else rows
            by_model = {}
            for r in pool:
                by_model.setdefault(r["model"], []).append(r)
            mq = {}
            for m, rs in by_model.items():
                pp = [(y, 1.0 / len(r["outputs"])) for r in rs for y in r["ys_log"]]
                mq[m] = {q: wq(pp, q) for q in (0.1, 0.5, 0.9)}
            test = [r for r in rows if r["fold"] == f] if mode == "cv" else rows
            for r in test:
                qd = mq.get(r["model"], g)
                total += score_row(qd[0.5], qd[0.1], qd[0.9], r["ys_log"])
        print(f"per-model {mode}: score={total / len(rows):.4f}")

    # 3) Oracle: по квантилям собственной строки (нижняя граница в метрике текущего вида).
    total = 0.0
    for r in rows:
        ys = sorted(r["ys_log"])
        n = len(ys)

        def sq(q):
            # взвешенный квантиль с весом 1/n у каждого ответа
            idx = math.ceil(q * n) - 1
            return ys[max(0, min(n - 1, idx))]
        total += score_row(sq(0.5), sq(0.1), sq(0.9), r["ys_log"])
    print(f"oracle own-row quantiles in-sample score={total / len(rows):.4f}")

    # Кэш для следующих шагов (без текстов промптов — их возьмём отдельно по prompt_id).
    cache = {
        "rows": [{k: r[k] for k in ("id", "prompt_id", "model", "input_tokens", "outputs", "fold", "source")} for r in rows],
        "prompts": prompts,
    }
    (HERE / "cache.json").write_text(json.dumps(cache))
    print("cache written:", HERE / "cache.json")


if __name__ == "__main__":
    main()
