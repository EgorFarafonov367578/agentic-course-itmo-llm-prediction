"""Проверка образа runner AR-09 через DockerRunner оценщика с настройками из окружения ARENA_*.

Запускает зонд окружения без модели и с каждой моделью эмбеддингов на самом длинном по символам
батче, самую медленную модель — ещё и на батче с наибольшим числом строк, и baseline на обоих;
ответ baseline проверяется метрикой. Завершается ошибкой, если лимиты cgroup, UID, сеть, запись,
время или ответ baseline расходятся с настройками. Это проверка среды, а не замер решения:
журнал кампании не используется. Окружение — то же, что у train-сервиса.

set -a; . ~/arena-ar09-c1/train.env; set +a
sg docker -c "uv run python cases/ar09/acceptance/runtime_check.py \
    --batches cases/ar09/dataset/data/castillo.train.batched.jsonl"
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluator.execution import make_runner  # noqa: E402
from evaluator.service import Settings  # noqa: E402

CASE = Path(__file__).resolve().parents[1]
PROBE = CASE / "acceptance" / "runtime_probe" / "solve.py"
BASELINE = CASE / "ways" / "baseline"


def memory_bytes(value: str) -> int:
    units = {"k": 1024, "m": 1024**2, "g": 1024**3}
    return int(value[:-1]) * units[value[-1].lower()] if value[-1].isalpha() else int(value)


def probe_checks(report: dict, settings: Settings) -> dict[str, bool]:
    return {
        "within_timeout": report["wall_seconds"] < settings.runner_timeout,
        "no_tokens": report["usage"]["total_tokens"] == 0,
        "uid": report["uid"] == 10001,
        "network_blocked": report["network_blocked"] is True,
        "only_tmp_writable": report["writable"] == {
            "/tmp": True, "/candidate": False, "/opt/models": False, "/": False},
        "cpu_max": report["cpu_max"] == f"{round(float(settings.runner_cpus) * 100000)} 100000",
        "memory_max": report["memory_max"] == str(memory_bytes(settings.runner_memory)),
        "pids_max": report["pids_max"] == str(settings.runner_pids_limit),
        "threads": set(report["env_threads"].values()) == {settings.runner_cpus},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.batches.open(encoding="utf-8") as source:
        batches = [json.loads(line) for line in source if line.strip()]
    longest = max(batches, key=lambda item: len(item["input"]))
    widest = max(batches, key=lambda item: len(json.loads(item["input"])["rows"]))
    settings = Settings.from_env()
    models = list(json.loads((CASE / "harness" / "models.json").read_text()))
    plan = [(longest, model) for model in [None, *models]] + [(widest, models[-1])]
    report: dict = {"image": settings.runner_image, "cpus": settings.runner_cpus,
                    "memory": settings.runner_memory, "timeout": settings.runner_timeout,
                    "batches": {item["id"]: {"input_chars": len(item["input"]),
                                             "rows": len(json.loads(item["input"])["rows"])}
                                for item in (longest, widest)}}
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as temporary:
        runner = make_runner(settings, Path(temporary) / "usage")
        for batch, model in plan:
            name = f"probe-{model or 'none'}-{batch['id']}"
            candidate = Path(temporary) / name
            candidate.mkdir()
            shutil.copy(PROBE, candidate / "solve.py")
            (candidate / "probe.json").write_text(json.dumps({"model": model}))
            candidate.chmod(0o755)
            for path in candidate.iterdir():
                path.chmod(0o644)
            result = runner(candidate, batch["input"])
            report[name] = {"wall_seconds": round(result.wall_seconds, 3), "usage": result.usage,
                            **json.loads(result.answer)}
            checks.update({f"{name}:{key}": value
                           for key, value in probe_checks(report[name], settings).items()})
        for batch in (longest, widest):
            candidate = Path(temporary) / f"baseline-{batch['id']}"
            shutil.copytree(BASELINE, candidate, ignore=shutil.ignore_patterns("__pycache__"))
            result = runner(candidate, batch["input"])
            scored = subprocess.run(
                [sys.executable, str(CASE / "metric" / "score.py")], capture_output=True,
                text=True, input=json.dumps({"example": batch, "answer": result.answer}),
                check=True, cwd="/")
            statistics = json.loads(scored.stdout)["statistics"]
            report[f"baseline-{batch['id']}"] = {
                "wall_seconds": round(result.wall_seconds, 3), "usage": result.usage,
                "rows": statistics["rows"], "invalid_rows": statistics["invalid_rows"],
                "row_loss": statistics["loss_sum"] / statistics["rows"]}
            checks[f"baseline-{batch['id']}:valid"] = statistics["invalid_rows"] == 0
            checks[f"baseline-{batch['id']}:within_timeout"] = (
                result.wall_seconds < settings.runner_timeout)
    failed = sorted(key for key, value in checks.items() if not value)
    print(json.dumps({**report, "failed_checks": failed, "passed": not failed}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
