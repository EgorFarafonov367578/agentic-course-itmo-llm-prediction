"""Закрытый оценщик AR-09 (public или private) на заданных адресе и порту.

`python -m evaluator` всегда слушает 0.0.0.0:8080, а на одной машине нужны два сервиса на
loopback. Настройки, как и там, берутся из окружения ARENA_*.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import uvicorn  # noqa: E402

from evaluator.service import Settings, create_app  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    arguments = parser.parse_args()
    uvicorn.run(create_app(Settings.from_env()), host=arguments.host, port=arguments.port,
                access_log=False)


if __name__ == "__main__":
    main()
