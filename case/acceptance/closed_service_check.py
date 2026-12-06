"""Синтетическая проверка закрытого контура AR-09 по env-шаблонам кампании и service.sh.

Ставит public.env и private.env из --deploy в отдельный каталог, заменяя
данные, state, токены, журнал и каталог остановки синтетическими; метрика, образ, лимиты и слоты
остаются рабочими. Public: pack -> submit -> client wait для baseline (score равен прямому
расчёту), мусорного ответа (40) и падающего решателя (failed, wait exit 3). Private: авторизованный
search-readiness с условиями кампании проходит, с неверным лимитом — нет. Настоящие public/private
данные и канонический журнал не используются, private-допуск не расходуется.

uv run python cases/ar09/acceptance/closed_service_check.py \
    --deploy cases/ar09/campaigns/c2/deploy --production /home/egor/arena-ar09-c2 \
    --max-solutions 20 --release-id ar09-c2-v1 --workdir ~/arena-ar09-c2/acceptance/closed-1
"""
import argparse
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

from train_service_check import baseline_answer, candidate, direct_score, synthetic_batches

REPO = Path(__file__).resolve().parents[3]
PORTS = {"public": 18994, "private": 18995}


def install(name: str, root: Path, deploy: Path, production: str) -> None:
    lines = []
    for line in (deploy / f"{name}.env.example").read_text().splitlines():
        key = line.split("=", 1)[0]
        if key not in {"ARENA_METRIC_PATH", "ARENA_SLOT_DIR"}:
            line = line.replace(production, str(root))
        lines.append(line)
    (root / f"{name}.env").write_text("\n".join(lines) + "\n")


def run(*command: str, check: bool = True, **options) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=check, cwd=REPO,
                          **options)


def client(*arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(sys.executable, "-m", "evaluator.client", *arguments, check=check)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--deploy", type=Path,
                        default=REPO / "cases" / "ar09" / "campaigns" / "c1" / "deploy")
    parser.add_argument("--production", default="/home/egor/arena-ar09-c1")
    parser.add_argument("--max-solutions", type=int, default=40)
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--output-count", type=int, default=5)
    parser.add_argument("--release-id", default="ar09-c1-v1")
    arguments = parser.parse_args()
    deploy = arguments.deploy.resolve()
    campaign = {"max_solutions": arguments.max_solutions, "finalists": arguments.finalists,
                "output_count": arguments.output_count, "release_id": arguments.release_id}
    root = arguments.workdir.resolve()
    root.mkdir(parents=True, mode=0o700)
    for path in ("secrets", "search", "search-control", "logs", "public/state", "private/state"):
        (root / path).mkdir(parents=True, mode=0o700)
    data = {name: synthetic_batches(seed) for name, seed in (("public", 11), ("private", 13))}
    for name, batches in data.items():
        (root / name / "dataset.jsonl").write_text(
            "".join(json.dumps(batch) + "\n" for batch in batches))
        token = root / "secrets" / f"{name}-token"
        token.write_text(secrets.token_hex(32) + "\n")
        token.chmod(0o600)
        install(name, root, deploy, arguments.production)
    journal = root / "search" / "search.sqlite3"
    run(sys.executable, "-m", "evaluator.search", "--journal", str(journal), "init",
        "--max-solutions", str(campaign["max_solutions"]))
    report: dict = {"workdir": str(root)}
    started = []
    try:
        for name, port in PORTS.items():
            environment = {**os.environ, "ARENA_AR09_ROOT": str(root),
                           "ARENA_AR09_PORT": str(port)}
            run(str(deploy / "service.sh"), name, "start", env=environment)
            started.append((name, environment))
        url, token = f"http://127.0.0.1:{PORTS['public']}", root / "secrets" / "public-token"
        expected_baseline = direct_score(data["public"], baseline_answer)
        cases = {
            "baseline": (candidate(root, "baseline"), "complete", 0, expected_baseline),
            "garbage": (candidate(root, "garbage", 'import json\nprint(json.dumps('
                                  '{"answer": "not json"}))\n'), "complete", 0, 40.0),
            "crash": (candidate(root, "crash", "raise SystemExit(1)\n"), "failed", 3, None),
        }
        for name, (directory, status, code, expected) in cases.items():
            bundle = root / f"{name}-bundle.json"
            client("pack", "--candidate", f"{name}={directory}", "--output", str(bundle))
            submitted = json.loads(client("submit", "--url", url, "--token-file", str(token),
                                          "--bundle", str(bundle)).stdout)
            output = root / f"{name}-public-status.json"
            waited = client("wait", "--url", url, "--token-file", str(token),
                            "--evaluation-id", submitted["evaluation_id"], "--output",
                            str(output), "--poll-seconds", "2", check=False)
            result = json.loads(output.read_text())
            scores = result.get("scores", [])
            score = scores[0]["score"] if len(scores) == 1 else None
            report[f"public-{name}"] = {
                "wait_exit": waited.returncode, "status": result["status"], "score": score,
                "fields": sorted(result),
                "passed": waited.returncode == code and result["status"] == status and (
                    score is None if expected is None else abs(score - expected) < 1e-9),
            }
        url, token = f"http://127.0.0.1:{PORTS['private']}", root / "secrets" / "private-token"
        expected = ["--require-campaign", "--max-solutions", str(campaign["max_solutions"]),
                    "--finalists", str(campaign["finalists"]), "--output-count",
                    str(campaign["output_count"]), "--release-id", campaign["release_id"]]
        ready = client("search-readiness", "--url", url, "--token-file", str(token), *expected,
                       check=False)
        wrong = client("search-readiness", "--url", url, "--token-file", str(token),
                       "--require-campaign", "--max-solutions",
                       str(campaign["max_solutions"] + 1), check=False)
        readiness = json.loads(ready.stdout) if ready.returncode == 0 else None
        report["private-readiness"] = {
            "exit": ready.returncode, "response": readiness, "wrong_limit_exit": wrong.returncode,
            "passed": ready.returncode == 0 and wrong.returncode != 0 and readiness is not None
            and readiness["mode"] == "campaign" and readiness["gate_enabled"] is True
            and readiness["journal_ready"] is True and readiness["evaluation_enabled"] is True
            and all(readiness[key] == value for key, value in campaign.items()),
        }
        report["passed"] = all(item["passed"] for key, item in report.items()
                               if isinstance(item, dict))
    finally:
        for name, environment in started:
            run(str(deploy / "service.sh"), name, "stop", env=environment, check=False)
    print(json.dumps(report, indent=2))
    if not report.get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
