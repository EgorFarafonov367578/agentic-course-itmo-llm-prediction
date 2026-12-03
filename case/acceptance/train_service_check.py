"""Синтетическая приёмка train-сервиса AR-09: submit -> train_wait -> result -> журнал.

Поднимает временный экземпляр evaluator.train на отдельном порту с теми же образом, метрикой,
лимитами и каталогом слотов, что у рабочего сервиса (env из --env), но с вымышленными батчами,
отдельными state, токеном и журналом. Кандидаты: baseline (FINISHED, score равен прямому расчёту
метрики), тот же baseline с бинарным файлом --large-mib МиБ (проверка пути больших пакетов и пика
памяти сервиса), мусорный ответ (FINISHED, score ровно 40) и падающий решатель (FAILED без score).
Реальные данные и канонический журнал не используются. Условия кампании берутся из env-файла:
conditions ID и campaign ID сохраняются, dataset ID заменяется синтетическим.

sg docker -c "uv run python cases/ar09/acceptance/train_service_check.py \
    --env ~/arena-ar09-c2/train.env --workdir ~/arena-ar09-c2/acceptance/run-1"
"""
import argparse
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CASE = REPO / "cases" / "ar09"
PORT = 18991
DATASET = "ar09-synthetic-acceptance-v1"


def read_env(path: Path) -> dict[str, str]:
    pairs = (line.split("=", 1) for line in path.read_text().splitlines()
             if line.strip() and not line.startswith("#"))
    return {key: value for key, value in pairs}


def synthetic_batches(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    words = "alpha beta gamma delta write code explain list python data sort table".split()
    batches = []
    for index, size in enumerate((40, 25, 60)):
        rows, outputs = [], {}
        for number in range(size):
            key = f"syn-{index}-{number:03d}"
            rows.append({"id": key, "prompt": " ".join(rng.choices(words, k=rng.randint(3, 40))),
                         "model": rng.choice(["model-a", "model-b"]),
                         "input_tokens": rng.randint(5, 900)})
            count = rng.choice([5, 10, 10, 10, 14, 20, 30])
            outputs[key] = [rng.randint(1, 3000) for _ in range(count)]
        batches.append({"id": f"synthetic-{index}", "input": json.dumps({"rows": rows}),
                        "reference": json.dumps({"output_tokens": outputs})})
    return batches


def run(*command: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=check, cwd=REPO)


def search(journal: Path, *arguments: str) -> dict:
    return json.loads(run(sys.executable, "-m", "evaluator.search", "--journal", str(journal),
                          *arguments).stdout or "{}")


def candidate(root: Path, name: str, source: str | None = None, blob_mib: int = 0) -> Path:
    directory = root / "candidates" / name
    if source is None:
        shutil.copytree(CASE / "ways" / "baseline", directory,
                        ignore=shutil.ignore_patterns("__pycache__"))
        if blob_mib:
            with (directory / "weights.bin").open("wb") as stream:
                for _ in range(blob_mib):
                    stream.write(os.urandom(1024 * 1024))
    else:
        directory.mkdir(parents=True)
        (directory / "solve.py").write_text(source)
    return directory


def direct_score(batches: list[dict], answer_of) -> float:
    results = []
    for batch in batches:
        answer = answer_of(batch)
        process = subprocess.run([sys.executable, str(CASE / "metric" / "score.py")],
                                 input=json.dumps({"example": batch, "answer": answer}),
                                 capture_output=True, text=True, check=True, cwd="/")
        results.append({"example_id": batch["id"], **json.loads(process.stdout)})
    process = subprocess.run([sys.executable, str(CASE / "metric" / "aggregate.py")],
                             input=json.dumps({"results": results}), capture_output=True,
                             text=True, check=True, cwd="/")
    return json.loads(process.stdout)["score"]


def baseline_answer(batch: dict) -> str:
    params = json.loads((CASE / "ways" / "baseline" / "params.json").read_text())
    rows = json.loads(batch["input"])["rows"]
    return json.dumps({row["id"]: {name: params[name] for name in ("pred", "lo", "hi")}
                       for row in rows})


def peak_rss_mib(pid: int) -> float:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise ValueError("VmHWM is unavailable")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--large-mib", type=int, default=256)
    parser.add_argument("--port", type=int, default=PORT)
    arguments = parser.parse_args()
    root = arguments.workdir.resolve()
    root.mkdir(parents=True, mode=0o700)
    batches = synthetic_batches()
    data = root / "dataset.jsonl"
    data.write_text("".join(json.dumps(batch) + "\n" for batch in batches))
    token = root / "token"
    token.write_text(secrets.token_hex(32) + "\n")
    token.chmod(0o600)
    journal = root / "search.sqlite3"
    configured = read_env(arguments.env)
    environment = {**os.environ, **configured, "ARENA_DATASET_PATH": str(data),
                   "ARENA_STATE_DIR": str(root / "state"), "ARENA_TOKEN_FILE": str(token),
                   "ARENA_DATASET_ID": DATASET,
                   "ARENA_CAMPAIGN_ID": configured["ARENA_CAMPAIGN_ID"] + "-acceptance"}
    conditions = configured["ARENA_CONDITIONS_ID"]
    log = (root / "service.log").open("w")
    service = subprocess.Popen(
        [sys.executable, "-m", "evaluator.train", "serve", "--host", "127.0.0.1",
         "--port", str(arguments.port)], env=environment, cwd=REPO, stdout=log, stderr=log)
    url = f"http://127.0.0.1:{arguments.port}"
    report: dict = {"workdir": str(root), "image": environment["ARENA_RUNNER_IMAGE"]}
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(url + "/healthz", timeout=2).read()
                break
            except OSError:
                time.sleep(1)
        search(journal, "init", "--max-solutions", "5")
        expected_baseline = direct_score(batches, baseline_answer)
        cases = {
            "baseline": (candidate(root, "baseline"), "FINISHED", 0, expected_baseline),
            "large": (candidate(root, "large", blob_mib=arguments.large_mib), "FINISHED", 0,
                      expected_baseline),
            "garbage": (candidate(root, "garbage", 'import json\nprint(json.dumps('
                                  '{"answer": "not json"}))\n'), "FINISHED", 0, 40.0),
            "crash": (candidate(root, "crash", "raise SystemExit(1)\n"), "FAILED", 3, None),
        }
        for name, (directory, status, code, expected) in cases.items():
            search(journal, "propose", "--id", name, "--directory", str(directory),
                   "--hypothesis", "acceptance", "--change", "synthetic acceptance",
                   "--tokens", "0", "--seconds", "0")
            submitted = json.loads(run(
                sys.executable, "-m", "evaluator.train", "submit", "--url", url,
                "--token-file", str(token), "--journal", str(journal), "--candidate", name,
                "--measurement", f"{name}-check", "--dataset", DATASET,
                "--conditions", conditions, "--train-data", str(data)).stdout)
            report.setdefault("peak_rss_mib", {})[name] = round(peak_rss_mib(service.pid), 1)
            output = root / f"{name}-record.json"
            waited = run(sys.executable, str(CASE / "tools" / "train_wait.py"), "--url", url,
                         "--token-file", str(token), "--evaluation-id",
                         submitted["evaluation_id"], "--journal", str(journal),
                         "--measurement", f"{name}-check", "--output", str(output),
                         "--poll-seconds", "2", check=False)
            record = json.loads(output.read_text())
            metrics = record["metrics"]
            score = metrics.get("score")
            checks = {
                "wait_exit": waited.returncode == code,
                "status": record["status"] == status,
                "score": (score is None) if expected is None
                else abs(score - expected) < 1e-9,
                "solver_tokens_zero": metrics["solver_tokens"] == 0
                and metrics["solver_unreported_attempts"] == 0,
                "judge_tokens_zero": metrics["judge_tokens"] == 0,
                "solver_seconds_measured": metrics["solver_seconds"] > 0,
            }
            report[name] = {"checks": checks, "status": record["status"], "score": score,
                            "expected": expected, "solver_seconds": metrics["solver_seconds"],
                            "judge_seconds": metrics["judge_seconds"]}
        exported = search(journal, "export")
        report["journal"] = {item["measurement_id"]: {
            key: item.get(key) for key in ("state", "score", "error")}
            for item in exported["measurements"]}
        report["journal_ok"] = (
            all(report["journal"][f"{name}-check"]["state"] == "succeeded"
                for name in ("baseline", "large", "garbage"))
            and report["journal"]["crash-check"]["state"] == "failed"
            and report["journal"]["crash-check"]["error"] == "evaluation_failed"
            and report["journal"]["crash-check"]["score"] is None)
        report["passed"] = report["journal_ok"] and all(
            all(report[name]["checks"].values()) for name in cases)
    finally:
        service.terminate()
        service.wait(timeout=30)
        log.close()
    print(json.dumps(report, indent=2))
    if not report.get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
