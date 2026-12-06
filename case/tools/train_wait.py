"""Ожидание train-проверки AR-09 одной командой, без опроса моделью.

Опрашивает только GET статуса train-сервиса. При RUNNING ждёт --poll-seconds, при FINISHED или
FAILED выполняет штатный `evaluator.train result`: он сохраняет запись в --output и закрывает
замер в журнале. Коды выхода как у `evaluator.client wait`: 0 — FINISHED, 3 — FAILED,
1 — неизвестный статус, неверный ответ или ошибка запроса; тогда result не вызывается.

uv run python cases/ar09/tools/train_wait.py --url http://127.0.0.1:18990 \
    --token-file ~/arena-ar09-c1/secrets/train-token --evaluation-id <id> \
    --journal ~/arena-ar09-c1/search/search.sqlite3 --measurement <id> --output <record.json>
"""
import argparse
import contextlib
import io
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluator import train  # noqa: E402
from evaluator.client import ClientError, request  # noqa: E402

TERMINAL = {"FINISHED": 0, "FAILED": 3}


def wait(
    fetch: Callable[[], dict], collect: Callable[[], None], *, poll_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, dict]:
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("poll interval must be positive and finite")
    while True:
        result = fetch()
        status = result.get("status")
        if status in TERMINAL:
            collect()
            return TERMINAL[status], result
        if status != "RUNNING":
            raise ValueError(f"unknown train status: {status!r}")
        sleep(poll_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wait for an AR-09 train check and save it")
    for name in ("--url", "--evaluation-id", "--measurement"):
        parser.add_argument(name, required=True)
    for name in ("--token-file", "--journal", "--output"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    arguments = parser.parse_args(argv)

    def fetch() -> dict:
        return request("GET", arguments.url, arguments.token_file,
                       evaluation_id=arguments.evaluation_id)

    def collect() -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            train.main(["result", "--url", arguments.url,
                        "--token-file", str(arguments.token_file),
                        "--evaluation-id", arguments.evaluation_id,
                        "--journal", str(arguments.journal),
                        "--measurement", arguments.measurement,
                        "--output", str(arguments.output)])

    try:
        code, result = wait(fetch, collect, poll_seconds=arguments.poll_seconds)
    except (ClientError, OSError, ValueError, KeyError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)}),
              file=sys.stderr)
        return 1
    print(json.dumps({"status": result["status"], "score": result.get("metrics", {}).get("score"),
                      "saved": str(arguments.output)}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
