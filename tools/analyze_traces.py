#!/usr/bin/env python3
"""Анализ закрытых трейсов оценщика: public и private по батчам.

Операторский сценарий: читает state сервисов арены (ответы кандидатов по батчам и
статистику метрики), локальные копии public/private и экспорт журналов, пишет в results/
только агрегаты — таблицы score, разложение на MAE и pinball, покрытие и ширину интервала,
парный бутстреп по семействам, разрезы по моделям и источникам, трейсы по батчам.
Построчные закрытые данные никуда не пишутся. Score пересчитывается по ответам и эталонам
и сверяется с записанным в оценщике (расхождение больше 1e-9 останавливает сценарий).

Нужны numpy. Запуск после tools/export_journal.py:

    python3 tools/analyze_traces.py \
        --data case/dataset/data \
        --state-c1 ~/arena-ar09-c1 --state-c2 ~/arena-ar09-c2 \
        --out results
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

PRIVATE_DS = "e53700e3f914ad4651ed83fad6d87114bab52fbeb9a2494d65132dd83c750aad"
PUBLIC_DS = "59f98996f7bfade22af2b782384619c3bde2cbd54d3e3eb62f70f9af7c5f7446"
SPLITS = ("train", "public", "private")
CAMPAIGNS = ("c1", "c2")
N_BOOT = 4000
SEED = 20261203
E18 = "e18-e1e4e9-stack"
BASELINE = "s01-baseline"
CONTROL = "d5-srckernel-lgb"


def load_split(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            rows.append(
                {
                    "id": rec["id"],
                    "model": rec["input"]["model"],
                    "source": rec["meta"]["source"],
                    "category": rec["meta"].get("category"),
                    "family": rec["meta"]["family"],
                    "ys": np.asarray(rec["reference"]["output_tokens"], dtype=np.float64),
                }
            )
    return rows


def row_losses(ys: np.ndarray, lo: float, pred: float, hi: float) -> tuple[float, ...]:
    y = np.log1p(ys)
    u_lo, u_hi = y - lo, y - hi
    pb_lo = float(np.mean(2 * np.maximum(0.1 * u_lo, -0.9 * u_lo)))
    pb_hi = float(np.mean(2 * np.maximum(0.9 * u_hi, -0.1 * u_hi)))
    mae = float(np.mean(np.abs(y - pred)))
    cov = float(np.mean((y >= lo) & (y <= hi)))
    return mae + pb_lo + pb_hi, mae, pb_lo, pb_hi, cov


def evaluate(rows: list[dict], preds: dict[str, dict]) -> dict[str, np.ndarray]:
    n = len(rows)
    arr: dict[str, np.ndarray] = {k: np.zeros(n) for k in ("loss", "mae", "pb_lo", "pb_hi", "cov")}
    missing = 0
    for i, r in enumerate(rows):
        p = preds.get(r["id"])
        if p is None:
            missing += 1
            arr["loss"][i] = 40.0  # штраф метрики за строку без ответа
            continue
        lo = np.log1p(max(p["lo"], 0))
        pred = np.log1p(max(p["pred"], 0))
        hi = np.log1p(max(p["hi"], 0))
        loss, mae, pb_lo, pb_hi, cov = row_losses(r["ys"], lo, pred, hi)
        arr["loss"][i], arr["mae"][i], arr["pb_lo"][i], arr["pb_hi"][i], arr["cov"][i] = (
            loss,
            mae,
            pb_lo,
            pb_hi,
            cov,
        )
    arr["missing"] = np.array(missing)
    return arr


def summarize(arr: dict[str, np.ndarray]) -> dict:
    return {
        "score": float(arr["loss"].mean()),
        "mae": float(arr["mae"].mean()),
        "pinball_lo": float(arr["pb_lo"].mean()),
        "pinball_hi": float(arr["pb_hi"].mean()),
        "coverage": float(arr["cov"].mean()),
        "missing_rows": int(arr["missing"]),
    }


def oracle(rows: list[dict]) -> dict[str, np.ndarray]:
    res = {k: np.zeros(len(rows)) for k in ("loss", "mae", "pb_lo", "pb_hi", "cov")}
    res["missing"] = np.array(0)
    for i, r in enumerate(rows):
        y = np.sort(np.log1p(r["ys"]))
        lo, pred, hi = (float(np.quantile(y, q)) for q in (0.1, 0.5, 0.9))
        loss, mae, pb_lo, pb_hi, cov = row_losses(r["ys"], lo, pred, hi)
        res["loss"][i], res["mae"][i], res["pb_lo"][i], res["pb_hi"][i], res["cov"][i] = (
            loss,
            mae,
            pb_lo,
            pb_hi,
            cov,
        )
    return res


def load_evaluations(pattern: str, journal_ids: dict[str, str]) -> dict[str, dict]:
    """journal id -> evaluation. Каталог оценки ключуется id оценки, а не digest-ом."""
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(pattern)):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        record_path = Path(path).parent.parent / "record.json"
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
        if record.get("status") != "complete":
            continue  # оборванная оценка не имеет score
        candidates = record.get("candidates") or []
        scored = {s.get("candidate_id"): s.get("digest") for s in record.get("scores") or []}
        by_id = {c.get("id"): c.get("digest") for c in candidates}
        digest = (
            candidates[0].get("digest")
            if len(candidates) == 1
            else by_id.get(data.get("candidate_id")) or scored.get(data.get("candidate_id"))
        )
        candidate_id = journal_ids.get(digest) or data.get("candidate_id") or Path(path).stem
        preds, batches = {}, []
        for ex in data["examples"]:
            st = ex.get("statistics") or {}
            solver = (ex.get("resources") or {}).get("solver") or {}
            batches.append(
                {
                    "example_id": ex["example_id"],
                    "rows": st.get("rows"),
                    "valid_rows": st.get("valid_rows"),
                    "invalid_rows": st.get("invalid_rows"),
                    "loss_sum": st.get("loss_sum"),
                    "mae_sum": st.get("mae_sum"),
                    "coverage_sum": st.get("coverage_sum"),
                    "width_sum": st.get("width_sum"),
                    "solver_wall_seconds": solver.get("wall_seconds"),
                }
            )
            if ex.get("answer"):
                preds.update(json.loads(ex["answer"]))
        recorded = (data.get("aggregation") or {}).get("score")
        out[candidate_id] = {
            "preds": preds,
            "batches": batches,
            "recorded_score": recorded,
            "invalid_rows": sum(b["invalid_rows"] or 0 for b in batches),
            "solver_seconds": sum(b["solver_wall_seconds"] or 0.0 for b in batches),
        }
    return out


def cluster_bootstrap(diff: np.ndarray, family_ix: np.ndarray, n_families: int, rng) -> dict:
    """Среднее parной разницы с SE и 95% CI; повторная выборка — по семействам запросов."""
    sums = np.bincount(family_ix, weights=diff, minlength=n_families)
    counts = np.bincount(family_ix, minlength=n_families)
    idx = rng.integers(0, n_families, size=(N_BOOT, n_families))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return {
        "mean": float(diff.mean()),
        "se": float(means.std(ddof=1)),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="case/dataset/data")
    parser.add_argument("--state-c1", default=os.path.expanduser("~/arena-ar09-c1"))
    parser.add_argument("--state-c2", default=os.path.expanduser("~/arena-ar09-c2"))
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    datasets = {s: load_split(Path(args.data) / f"castillo.{s}.jsonl") for s in SPLITS}
    family_cv = json.loads((out / "family-cv.json").read_text(encoding="utf-8"))
    journals = {
        c: json.loads((out / f"journal-{c}.json").read_text(encoding="utf-8")) for c in CAMPAIGNS
    }

    result: dict = {
        "dataset": {
            s: {
                "rows": len(r),
                "families": len({x["family"] for x in r}),
                "answers": int(sum(len(x["ys"]) for x in r)),
            }
            for s, r in datasets.items()
        },
        "oracle": {s: summarize(oracle(r)) for s, r in datasets.items()},
    }
    per_row: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    traces: dict[str, dict] = {}
    metrics: dict[tuple[str, str, str], dict] = {}
    for campaign, state in (("c1", args.state_c1), ("c2", args.state_c2)):
        journal_ids = {c["digest"]: c["id"] for c in journals[campaign]["candidates"]}
        for split, pattern in (
            ("public", f"{state}/public/state/{PUBLIC_DS}/public/*/details/*.json"),
            ("private", f"{state}/private/state/{PRIVATE_DS}/details/*.json"),
        ):
            evaluations = load_evaluations(pattern, journal_ids)
            traces[f"{split}-{campaign}"] = {}
            for candidate_id, ev in sorted(evaluations.items()):
                arr = evaluate(datasets[split], ev["preds"])
                summary = summarize(arr)
                if ev["recorded_score"] is not None and ev["invalid_rows"] == 0:
                    assert abs(summary["score"] - ev["recorded_score"]) < 1e-9, (
                        campaign,
                        split,
                        candidate_id,
                        summary["score"],
                        ev["recorded_score"],
                    )
                key = (campaign, split, candidate_id)
                if key in per_row:  # контроль d5 измерен в обеих сериях private
                    metrics[key]["also_measured_in"] = metrics[key].get("also_measured_in", [])
                    metrics[key]["also_measured_in"].append(f"ar09-{campaign}-v1")
                    continue
                per_row[key] = arr
                metrics[key] = {
                    **summary,
                    "recorded_score": ev["recorded_score"],
                    "solver_seconds_private": ev["solver_seconds"] if split == "private" else None,
                    "release": f"ar09-{campaign}-v1",
                }
                traces[f"{split}-{campaign}"][candidate_id] = {
                    "release": f"ar09-{campaign}-v1",
                    "score": ev["recorded_score"],
                    "batches": ev["batches"],
                }
            (out / "traces" / f"{split}-{campaign}.json").write_text(
                json.dumps(traces[f"{split}-{campaign}"], ensure_ascii=False, separators=(",", ":"))
                + "\n",
                encoding="utf-8",
            )

    # ---- единая таблица кандидатов
    candidates = []
    for campaign in CAMPAIGNS:
        for c in journals[campaign]["candidates"]:
            cv = family_cv[campaign].get(c["id"], {})
            measurements = [
                m for m in journals[campaign]["measurements"] if m["candidate_id"] == c["id"]
            ]
            train = [
                m["score"] for m in measurements if m["split"] == "train" and m["score"] is not None
            ]
            row = {
                "campaign": campaign,
                "proposal": c["proposal"],
                "id": c["id"],
                "parents": c["parents"],
                "created_at": c["created_at"],
                "hypothesis": c["hypothesis"],
                "family_cv": cv.get("cv"),
                "family_cv_raw": cv.get("raw"),
                "train_service_in_sample": train[0] if train else None,
                "public": metrics.get((campaign, "public", c["id"])),
                "private": metrics.get((campaign, "private", c["id"])),
                "measurements": [
                    {k: m[k] for k in ("id", "split", "state", "error", "finished_at")}
                    for m in measurements
                ],
            }
            if campaign == "c2" and (c["id"], "public") == (CONTROL, "public"):
                row["public"] = metrics.get(("c1", "public", CONTROL))  # контроль не перемерялся
            candidates.append(row)
    result["candidates"] = candidates
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "campaign",
                "proposal",
                "id",
                "family_cv",
                "family_cv_raw",
                "train_service",
                "public",
                "private",
                "public_mae",
                "public_coverage",
                "private_mae",
                "private_coverage",
            ]
        )
        for c in sorted(candidates, key=lambda x: (x["campaign"], x["proposal"])):
            writer.writerow(
                [
                    c["campaign"],
                    c["proposal"],
                    c["id"],
                    c["family_cv"],
                    c["family_cv_raw"],
                    c["train_service_in_sample"],
                    (c["public"] or {}).get("score"),
                    (c["private"] or {}).get("score"),
                    (c["public"] or {}).get("mae"),
                    (c["public"] or {}).get("coverage"),
                    (c["private"] or {}).get("mae"),
                    (c["private"] or {}).get("coverage"),
                ]
            )

    # ---- парный бутстреп
    def boot(split: str, a: tuple[str, str, str], b: tuple[str, str, str]) -> dict:
        rows = datasets[split]
        families = sorted({r["family"] for r in rows})
        index = {f: i for i, f in enumerate(families)}
        ix = np.array([index[r["family"]] for r in rows])
        return cluster_bootstrap(per_row[a]["loss"] - per_row[b]["loss"], ix, len(families), rng)

    pairs = []
    c2p = lambda cid: ("c2", "private", cid)  # noqa: E731
    c1p = lambda cid: ("c1", "private", cid)  # noqa: E731
    c2u = lambda cid: ("c2", "public", cid)  # noqa: E731
    c1u = lambda cid: ("c1", "public", cid)  # noqa: E731
    private_pairs = [
        (c2p(E18), c2p(CONTROL)),
        (c2p("e15-e2e9-stack"), c2p(CONTROL)),
        (c2p("e10-blende1e6-affi"), c2p(CONTROL)),
        (c2p("e1-richknn-lgb"), c2p(CONTROL)),
        (c2p(E18), c2p("e15-e2e9-stack")),
        (c2p(E18), c2p("e10-blende1e6-affi")),
        (c2p(E18), c1p(BASELINE)),
        (c2p(CONTROL), c1p(BASELINE)),
        (c1p("d4-knnfeat-lgb"), c1p(CONTROL)),
        (c1p("b5-lgbens"), c1p("c3-knn-e5len")),
    ]
    for a, b in private_pairs:
        pairs.append({"split": "private", "a": a[2], "b": b[2], "a_minus_b": boot("private", a, b)})
    for cid in (
        "e15-e2e9-stack",
        E18,
        "e16-e4e9-stack",
        "e10-blende1e6-affi",
        "e9-lexknn-lgb",
        "e5-stack-affi",
        "e13-lite-stack",
        "e4-allfeat-lgb",
        "e2b-dense-text-lgb",
        "e1-richknn-lgb",
        "e6-lexknn-lgb",
    ):
        pairs.append(
            {
                "split": "public",
                "a": cid,
                "b": CONTROL,
                "a_minus_b": boot("public", c2u(cid), c1u(CONTROL)),
            }
        )
    for cid in (
        "d4-knnfeat-lgb",
        "d3-knn2-lgb-blend",
        "c3-knn-e5len",
        "b5-lgbens",
        "b3-lgbm-lsa",
        "c1-knn-minilm",
        "b2-srcquantiles",
        BASELINE,
    ):
        pairs.append(
            {
                "split": "public",
                "a": cid,
                "b": CONTROL,
                "a_minus_b": boot("public", c1u(cid), c1u(CONTROL)),
            }
        )
    result["paired_bootstrap"] = pairs
    result["private"] = {
        "ar09-c1-v1": [
            {"id": c[2], **{k: v for k, v in metrics[c].items() if k != "also_measured_in"}}
            for c in sorted(per_row)
            if c[0] == "c1" and c[1] == "private"
        ],
        "ar09-c2-v1": [
            {"id": c[2], **{k: v for k, v in metrics[c].items() if k != "also_measured_in"}}
            for c in sorted(per_row)
            if c[0] == "c2" and c[1] == "private"
        ],
    }

    # ---- разрезы private для всех финалистов обеих серий
    rows = datasets["private"]
    P = {c[2]: per_row[c] for c in per_row if c[1] == "private"}
    order = [
        BASELINE,
        "b5-lgbens",
        "c3-knn-e5len",
        "d4-knnfeat-lgb",
        CONTROL,
        "e1-richknn-lgb",
        "e10-blende1e6-affi",
        "e15-e2e9-stack",
        E18,
    ]
    breakdown: dict[str, dict] = {}
    for field in ("model", "source", "category"):
        values = np.array([r[field] for r in rows])
        table = {}
        for v in sorted(set(values)):
            m = values == v
            table[v] = {"rows": int(m.sum()), **{c: float(P[c]["loss"][m].mean()) for c in order}}
        breakdown[field] = table
    median = np.array([np.median(np.log1p(r["ys"])) for r in rows])
    edges = np.quantile(median, [1 / 3, 2 / 3])
    tercile = np.searchsorted(edges, median)
    table = {}
    for b, name in enumerate(("short", "medium", "long")):
        m = tercile == b
        table[name] = {"rows": int(m.sum()), **{c: float(P[c]["loss"][m].mean()) for c in order}}
    table["edges_log1p"] = [float(edges[0]), float(edges[1])]
    breakdown["true_length_tercile"] = table
    result["private_breakdown"] = breakdown

    # ---- доля ошибки e18, которая является шумом генерации: оракул по источникам и моделям
    oracle_loss = oracle(rows)["loss"]
    for field in ("source", "model"):
        values = np.array([r[field] for r in rows])
        breakdown[f"oracle_by_{field}"] = {
            v: float(oracle_loss[values == v].mean()) for v in sorted(set(values))
        }
        breakdown[f"noise_share_of_e18_by_{field}"] = {
            v: breakdown[f"oracle_by_{field}"][v] / breakdown[field][v][E18]
            for v in breakdown[f"oracle_by_{field}"]
        }

    e18 = P[E18]
    result["error_profile_private"] = {
        "mae_quantiles": {
            q: float(np.quantile(e18["mae"], float(q)))
            for q in ("0.5", "0.75", "0.9", "0.95", "0.99")
        },
        "share_rows_mae_above": {
            t: float((e18["mae"] > float(t)).mean()) for t in ("0.25", "0.5", "1.0")
        },
        "share_of_mae_from_worst_rows": {
            t: float(
                np.sort(e18["mae"])[::-1][: int(len(rows) * float(t))].sum() / e18["mae"].sum()
            )
            for t in ("0.01", "0.05", "0.10", "0.20")
        },
    }
    base = P[BASELINE]["loss"].mean()
    oracle_private = result["oracle"]["private"]["score"]
    result["gap_closed_towards_oracle_private"] = {
        c: float((base - P[c]["loss"].mean()) / (base - oracle_private)) for c in order
    }

    # ---- шум генерации: разброс ответов одной строки против разброса медиан между строками
    result["answer_spread_log1p"] = {}
    for split, split_rows in datasets.items():
        sources = sorted({r["source"] for r in split_rows})
        table = {}
        for source in sources:
            subset = [r["ys"] for r in split_rows if r["source"] == source]
            medians = np.array([np.median(np.log1p(ys)) for ys in subset])
            inner = np.array([np.subtract(*np.percentile(np.log1p(ys), [75, 25])) for ys in subset])
            table[source] = {
                "rows": len(subset),
                "iqr_of_row_medians": float(np.subtract(*np.percentile(medians, [75, 25]))),
                "mean_inner_iqr": float(inner.mean()),
                "mean_answers_per_row": float(np.mean([len(ys) for ys in subset])),
            }
        result["answer_spread_log1p"][split] = table

    (out / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"written {out}/analysis.json, scores.csv, traces/, paired bootstrap, breakdowns")
    for c in sorted(candidates, key=lambda x: (x["campaign"], x["proposal"])):
        pub = (c["public"] or {}).get("score")
        priv = (c["private"] or {}).get("score")
        print(
            f"{c['campaign']} #{c['proposal']:>2} {c['id']:<24} cv={c['family_cv']} "
            f"public={pub} private={priv}"
        )


if __name__ == "__main__":
    main()
