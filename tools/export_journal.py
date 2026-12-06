#!/usr/bin/env python3
"""Экспорт журнала арены (search.sqlite3) в JSON без снимков.

Журнал хранит снимок файлов каждого кандидата как BLOB, поэтому весит гигабайты.
Экспорт содержит всё остальное: предложения (гипотеза, изменение, родители, digest,
время) и замеры (split, состояние, score, тайминги, номер предложения на момент
завершения). База открывается только на чтение.

    python3 tools/export_journal.py ~/arena-ar09-c1/search/search.sqlite3 results/journal-c1.json
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(journal: Path, out: Path) -> dict:
    con = sqlite3.connect(f"file:{journal}?mode=ro", uri=True)
    con.execute("BEGIN")
    max_solutions, stopped_at, stop_reason, finalization = con.execute(
        "select max_solutions, stopped_at, stop_reason, finalization from campaign"
    ).fetchone()
    candidates = []
    for proposal, candidate_id, record in con.execute(
        "select proposal, id, record from candidates order by proposal"
    ):
        rec = json.loads(record)
        candidates.append(
            {
                "proposal": proposal,
                "id": candidate_id,
                "hypothesis": rec.get("hypothesis"),
                "change": rec.get("change"),
                "parents": rec.get("parents"),
                "created_at": rec.get("created_at"),
                "digest": rec.get("digest"),
                "resources": rec.get("resources"),
            }
        )
    measurements = []
    for measurement_id, candidate_id, record in con.execute(
        "select id, candidate_id, record from measurements order by completion_order"
    ):
        rec = json.loads(record)
        comparison = rec.get("comparison") or {}
        measurements.append(
            {
                "id": measurement_id,
                "candidate_id": candidate_id,
                "split": comparison.get("split"),
                "subset_id": comparison.get("subset_id"),
                "state": rec.get("state"),
                "score": rec.get("score"),
                "error": rec.get("error"),
                "started_at": rec.get("started_at"),
                "finished_at": rec.get("finished_at"),
                "elapsed_seconds": rec.get("elapsed_seconds"),
                "solver": rec.get("solver"),
                "judge": rec.get("judge"),
                "proposal_count_at_finish": rec.get("proposal_count_at_finish"),
            }
        )
    con.close()
    result = {
        "journal_path": str(journal),
        "journal_sha256": sha256_of_file(journal),
        "journal_bytes": journal.stat().st_size,
        "max_solutions": int(max_solutions),
        "stopped_at": stopped_at,
        "stop_reason": stop_reason,
        "finalization": json.loads(finalization) if finalization else None,
        "candidates": candidates,
        "measurements": measurements,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    result = export(Path(sys.argv[1]), Path(sys.argv[2]))
    print(
        f"{sys.argv[2]}: {len(result['candidates'])} предложений, "
        f"{len(result['measurements'])} замеров, sha256 {result['journal_sha256'][:16]}…"
    )


if __name__ == "__main__":
    main()
