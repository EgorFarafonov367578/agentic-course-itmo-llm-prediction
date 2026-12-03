"""Проверка открытого train против manifest.json и batches.json. Public и private не читает.

Сверяет хэши, уникальность id, число записанных длин в строке, разбивку по источникам,
prompt_ids_sha256, число семейств и воспроизводимость нарезки batch.make_batches.

uv run python cases/ar09/acceptance/data_check.py
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "dataset"
sys.path.insert(0, str(DATASET))

from batch import BATCH_SEED, MAX_CHARS, MAX_ROWS, make_batches  # noqa: E402

MIN_OUTPUTS, MAX_OUTPUTS = 5, 30


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads((DATASET / "manifest.json").read_text())
    batches_manifest = json.loads((DATASET / "batches.json").read_text())
    rows_path = DATASET / "data" / "castillo.train.jsonl"
    batched_path = DATASET / "data" / "castillo.train.batched.jsonl"
    expected, expected_batches = manifest["splits"]["train"], batches_manifest["splits"]["train"]
    with rows_path.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    with batched_path.open(encoding="utf-8") as source:
        batched = [json.loads(line) for line in source if line.strip()]

    ids = [r["id"] for r in records]
    counts = collections.Counter(len(r["reference"]["output_tokens"]) for r in records)
    prompts = {r["meta"]["prompt_id"] for r in records}
    rebuilt = make_batches(records, "train", max_rows=MAX_ROWS, max_chars=MAX_CHARS,
                           seed=BATCH_SEED)
    batch_rows = []
    for batch in batched:
        row_ids = [row["id"] for row in json.loads(batch["input"])["rows"]]
        reference = json.loads(batch["reference"])["output_tokens"]
        batch_rows.append((len(row_ids), len(set(row_ids)), set(row_ids) == set(reference),
                           len(batch["input"])))
    checks = {
        "versions": (manifest["version"], batches_manifest["version"]) == (
            "castillo-sanitized-family-split-v2", "castillo-batched-v2"),
        "rows_sha256": sha256(rows_path) == expected["file_sha256"],
        "batched_sha256": sha256(batched_path) == expected_batches["file_sha256"],
        "rows": len(records) == expected["rows"] == expected_batches["rows"],
        "unique_ids": len(set(ids)) == len(ids),
        "outputs_5_30": min(counts) >= MIN_OUTPUTS and max(counts) <= MAX_OUTPUTS,
        "nonnegative_int_outputs": all(type(v) is int and v >= 0 for r in records
                                       for v in r["reference"]["output_tokens"]),
        "rows_by_source": dict(sorted(collections.Counter(
            r["meta"]["source"] for r in records).items())) == expected["rows_by_source"],
        "prompts": len(prompts) == expected["prompts"],
        "prompt_ids_sha256": hashlib.sha256("\n".join(sorted(prompts)).encode()).hexdigest()
        == expected["prompt_ids_sha256"],
        "families": len({r["meta"]["family"] for r in records}) == expected["families"],
        "batches": len(batched) == expected_batches["batches"],
        "batches_reproducible": rebuilt == batched,
        "batch_ids_unique": all(n == unique for n, unique, _, _ in batch_rows),
        "batch_reference_matches_input": all(match for _, _, match, _ in batch_rows),
        "rows_per_batch": (min(n for n, *_ in batch_rows), max(n for n, *_ in batch_rows))
        == (expected_batches["rows_per_batch"]["min"], expected_batches["rows_per_batch"]["max"]),
        "max_input_chars": max(size for *_, size in batch_rows)
        == expected_batches["max_input_chars"],
    }
    print(json.dumps({
        "checks": checks,
        "passed": all(checks.values()),
        "rows": len(records),
        "batches": len(batched),
        "outputs_per_row": dict(sorted(counts.items())),
    }, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
