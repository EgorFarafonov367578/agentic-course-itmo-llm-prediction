"""Разведка: как выглядят промпты разных источников/категорий, различимость по префиксам."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_rows  # noqa: E402

rows = load_rows()

print("== source x category ==")
sc = Counter((r["source"], r["category"]) for r in rows)
for (src, cat), n in sorted(sc.items(), key=lambda kv: -kv[1]):
    print(f"{src:15s} {cat:20s} {n}")

print("\n== первые 120 символов промпта, 3 примера на источник ==")
by_source = defaultdict(list)
for r in rows:
    by_source[r["source"]].append(r)
for src, rs in sorted(by_source.items()):
    print(f"\n--- {src} ({len(rs)}) ---")
    for r in rs[:3]:
        head = r["prompt"][:120].replace("\n", "\\n")
        print(f"  [{r['input_tokens']:5d}t] {head}")

print("\n== доля строк, начинающихся с самых частых 24-символьных префиксов, по источникам ==")
for src, rs in sorted(by_source.items()):
    prefixes = Counter(r["prompt"][:24] for r in rs)
    top = prefixes.most_common(6)
    share = sum(n for _, n in top) / len(rs)
    print(f"{src:15s} top6_share={share:.2f}")
    for p, n in top:
        print(f"    {n:6d}  {p!r}")
