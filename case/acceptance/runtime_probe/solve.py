"""Зонд окружения runner AR-09; решением кампании не является.

Внутри контейнера решателя проверяет импорты, загрузку модели эмбеддингов из /opt/models без сети,
время кодирования всех запросов батча, лимиты потоков и памяти, отсутствие сети и записи вне /tmp.
Вместо прогноза возвращает отчёт в поле answer; модель выбирает probe.json рядом со скриптом.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

CONFIG = json.loads((Path(__file__).resolve().parent / "probe.json").read_text())


def timed(action):
    started = time.monotonic()
    value = action()
    return value, round(time.monotonic() - started, 3)


def writable(path: str) -> bool:
    try:
        with open(Path(path) / ".probe", "w") as stream:
            stream.write("x")
        os.remove(Path(path) / ".probe")
        return True
    except OSError:
        return False


def network_blocked() -> bool:
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
        return False
    except OSError:
        return True


def cgroup(name: str) -> str | None:
    path = Path("/sys/fs/cgroup") / name
    return path.read_text().strip() if path.exists() else None


def tabular() -> dict:
    import catboost
    import lightgbm
    import numpy as np
    import pandas
    import scipy
    import sklearn
    import xgboost

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2000, 8)), rng.normal(size=2000)
    lightgbm.LGBMRegressor(n_estimators=20, objective="quantile", alpha=0.9,
                           verbose=-1).fit(x, y).predict(x[:5])
    xgboost.XGBRegressor(n_estimators=20).fit(x, y).predict(x[:5])
    catboost.CatBoostRegressor(iterations=20, verbose=False,
                               train_dir="/tmp/catboost").fit(x, y).predict(x[:5])
    return {module.__name__: module.__version__ for module in (
        catboost, lightgbm, np, pandas, scipy, sklearn, xgboost)}


def embeddings(prompts: list[str]) -> dict:
    import sentence_transformers
    import torch
    import transformers

    report: dict = {"versions": {module.__name__: module.__version__ for module in (
        sentence_transformers, torch, transformers)}, "torch_threads": torch.get_num_threads()}
    if CONFIG["model"] is None:
        return report
    path = Path(os.environ["ARENA_MODELS_DIR"]) / CONFIG["model"]
    model, report["load_seconds"] = timed(
        lambda: sentence_transformers.SentenceTransformer(str(path), device="cpu"))
    vectors, report["encode_seconds"] = timed(lambda: model.encode(prompts, batch_size=32))
    report.update(model=CONFIG["model"], max_seq_length=model.max_seq_length,
                  shape=list(vectors.shape))
    return report


def main() -> None:
    started = time.monotonic()
    rows = json.loads(json.load(sys.stdin)["input"])["rows"]
    tabular_versions, tabular_seconds = timed(tabular)
    embedding_report, embedding_seconds = timed(lambda: embeddings([r["prompt"] for r in rows]))
    report = {
        "rows": len(rows),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)),
        "cpu_max": cgroup("cpu.max"),
        "memory_max": cgroup("memory.max"),
        "pids_max": cgroup("pids.max"),
        "env_threads": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS")},
        "uid": os.getuid(),
        "network_blocked": network_blocked(),
        "writable": {path: writable(path) for path in ("/tmp", "/candidate", "/opt/models", "/")},
        "tabular": tabular_versions,
        "tabular_seconds": tabular_seconds,
        "embeddings": embedding_report,
        "embedding_seconds": embedding_seconds,
        "inside_seconds": round(time.monotonic() - started, 3),
    }
    json.dump({"answer": json.dumps(report)}, sys.stdout)


if __name__ == "__main__":
    main()
