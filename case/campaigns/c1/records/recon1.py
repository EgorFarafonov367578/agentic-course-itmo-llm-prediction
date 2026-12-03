"""Разведка train AR-09 для плана направлений поиска (оркестратор), stdlib-only.

Читает открытый cases/ar09/dataset/data/castillo.train.jsonl, печатает сводки:
распределения по моделям/источникам, объясняемая доля дисперсии медианы
группировками, корреляция моделей внутри запроса, вклад длины запроса.
Числа идут в board/findings/orchestrator.md.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

TRAIN = Path("cases/ar09/dataset/data/castillo.train.jsonl")

rows = []
with TRAIN.open(encoding="utf-8") as source:
    for line in source:
        if line.strip():
            rows.append(json.loads(line))

print(f"rows={len(rows)}")


def stats(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def median(sorted_vals):
    n = len(sorted_vals)
    mid = n // 2
    return sorted_vals[mid] if n % 2 else (sorted_vals[mid - 1] + sorted_vals[mid]) / 2


def quantile(sorted_vals, q):
    idx = min(int(q * (len(sorted_vals) - 1) + 0.5), len(sorted_vals) - 1)
    return sorted_vals[idx]


row_median = []
row_iqr = []
for r in rows:
    y = sorted(math.log1p(v) for v in r["reference"]["output_tokens"])
    row_median.append(median(y))
    row_iqr.append(quantile(y, 0.9) - quantile(y, 0.1))

mean_med, std_med = stats(row_median)
print(f"row median log1p: mean={mean_med:.3f} std={std_med:.3f}")
mean_iqr, _ = stats(row_iqr)
print(f"row IQR 0.1..0.9 log1p: mean={mean_iqr:.3f}")


def r2_of(key):
    groups = defaultdict(list)
    for r, m in zip(rows, row_median, strict=True):
        groups[key(r)].append(m)
    grand = sum(row_median) / len(row_median)
    total = sum((m - grand) ** 2 for m in row_median)
    within = 0.0
    for g in groups.values():
        gm = sum(g) / len(g)
        within += sum((v - gm) ** 2 for v in g)
    return len(groups), 1 - within / total


for name, key in [
    ("model", lambda r: r["input"]["model"]),
    ("source", lambda r: r["meta"]["source"]),
    ("model x source", lambda r: (r["input"]["model"], r["meta"]["source"])),
    ("model x category", lambda r: (r["input"]["model"], r["meta"].get("category"))),
    ("model x source x category",
     lambda r: (r["input"]["model"], r["meta"]["source"], r["meta"].get("category"))),
]:
    groups, r2 = r2_of(key)
    print(f"{name}: groups={groups} R2_of_row_median={r2:.4f}")

# Корреляция медиан ответов разных моделей на одном запросе.
by_prompt = defaultdict(dict)
for r, m in zip(rows, row_median, strict=True):
    by_prompt[r["meta"]["prompt_id"]][r["input"]["model"]] = m
models = sorted({r["input"]["model"] for r in rows})
pairs = [(models[i], models[j]) for i in range(len(models)) for j in range(i + 1, len(models))]
shared = defaultdict(list)
for per_prompt in by_prompt.values():
    for a, b in pairs:
        if a in per_prompt and b in per_prompt:
            shared[(a, b)].append((per_prompt[a], per_prompt[b]))
corrs = []
for (a, b), vals in shared.items():
    if len(vals) < 30:
        continue
    xs = [v for v, _ in vals]
    ys = [v for _, v in vals]
    mx, sx = stats(xs)
    my, sy = stats(ys)
    cov = sum((x - mx) * (y - my) for x, y in vals) / len(vals)
    corrs.append((cov / (sx * sy), len(vals), a, b))
corrs.sort(reverse=True)
flat = [c for c, *_ in corrs]
print(f"cross-model corr of row median: mean={sum(flat) / len(flat):.3f} "
      f"min={min(flat):.3f} max={max(flat):.3f}")
for c, n, a, b in corrs[:2] + corrs[-2:]:
    print(f"  {a.split('/')[-1]:<24} {b.split('/')[-1]:<24} r={c:.3f} n={n}")

# corr(log1p input_tokens, row median)
inp = [math.log1p(r["input"]["input_tokens"]) for r in rows]
mi, si = stats(inp)
cov = sum((x - mi) * (m - mean_med) for x, m in zip(inp, row_median, strict=True)) / len(inp)
print(f"corr(log1p input_tokens, row median) = {cov / (si * std_med):.3f}")

srcs = defaultdict(int)
mcnt = defaultdict(int)
for r in rows:
    srcs[r["meta"]["source"]] += 1
    mcnt[r["input"]["model"]] += 1
print("sources:", dict(sorted(srcs.items(), key=lambda kv: -kv[1])))
print("models:")
for m, n in sorted(mcnt.items(), key=lambda kv: -kv[1]):
    print(f"  {m:<42} {n}")
counts = [len(v) for v in by_prompt.values()]
counts.sort()
print(f"models per prompt: mean={sum(counts) / len(counts):.2f} p50={median(counts)} "
      f"min={counts[0]} max={counts[-1]}")
