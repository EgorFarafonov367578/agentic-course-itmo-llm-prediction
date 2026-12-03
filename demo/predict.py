#!/usr/bin/env python3
"""Демо итоговой модели AR-09: прогноз длины ответа LLM по «запрос × модель».

Модель — замороженный снимок кандидата e18-e1e4e9-stack (победитель кампании c2 на private).
Это обычная программа, а не агентский навык: CLI запускает её в том же образе и с теми же
ограничениями, что и оценщик арены (docker: без сети, 4 CPU, 4 ГБ, только /tmp на запись), и
печатает pred — медиану и lo..hi — интервал 10–90 % числа выходных токенов.

    python3 demo/predict.py models
    python3 demo/predict.py predict "Write a Python function ..." --model <имя из models>
    python3 demo/predict.py predict --rows rows.json --output preds.json
    python3 demo/predict.py score --rows rows.json --reference ref.json --predictions preds.json
    python3 demo/predict.py demo --split public --n 40 --seed 1   # против baseline, с метрикой
    python3 demo/predict.py demo --n 40 --save /tmp/ar09-demo     # + файлы для predict и score

Снимок нужен целиком, с артефактами (169 МБ); в Git они не входят. Путь берётся из --solver,
переменной AR09_SOLVER, case/ways/e18-e1e4e9-stack или соседнего arena-main. Восстановить снимок
из журнала арены:
    uv run python -m evaluator.search --journal ~/arena-ar09-c2/search/search.sqlite3 \
        restore --candidate e18-e1e4e9-stack --directory <путь>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "e18-e1e4e9-stack"
DEFAULT_IMAGE = "arena-ar09-runner:c1-20261104"
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct-1M",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "microsoft/Phi-4-mini-instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Ministral-8B-Instruct-2410",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
]
ARTIFACTS = (
    "emb.npy",
    "pairs.npz",
    "vocab.json",
    "idf.npy",
    "coef.npy",
    "intercept.npy",
    "svd_components.npy",
    "prompt_svd.npy",
    "pca_components.npy",
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"ar09_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_solver(explicit: str | None) -> Path:
    """Первый каталог с полным снимком (код + артефакты). Каталог только с кодом — не годится:
    артефакты в Git не входят."""
    seen, incomplete = [], []
    fallbacks = [
        ROOT / "case/ways" / CANDIDATE,
        ROOT.parent / "arena-main/cases/ar09/ways" / CANDIDATE,
    ]
    for candidate in [explicit, os.environ.get("AR09_SOLVER"), *fallbacks]:
        if not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        complete = (path / "solve.py").is_file() and (path / "params.json").is_file()
        if path in seen or not complete:
            continue
        seen.append(path)
        if all((path / name).is_file() for name in ARTIFACTS):
            return path
        incomplete.append(path)
    if incomplete:
        listed = "; ".join(str(p) for p in incomplete)
        sys.exit(
            f"В снимке нет артефактов (они не входят в Git): {listed}\n"
            "Восстановите снимок из журнала арены командой restore (см. docstring) "
            "и укажите --solver."
        )
    sys.exit("Снимок e18-e1e4e9-stack не найден: укажите --solver или AR09_SOLVER (см. docstring).")


def estimate_tokens(text: str) -> int:
    """Грубая оценка числа токенов для произвольного текста: ~4 символа на токен для ASCII,
    ~1.5 для остальных (в датасете input_tokens посчитан токенизатором самой модели)."""
    ascii_chars = sum(ord(ch) < 128 for ch in text)
    other = len(text) - ascii_chars
    return max(1, round(ascii_chars / 4 + other / 1.5))


def run_solver(solver: Path, rows: list[dict], image: str, timeout: float) -> tuple[dict, float]:
    """Один запуск solve.py по протоколу runner арены; возвращает {id: {pred, lo, hi}} и секунды."""
    task = json.dumps(
        {"input": json.dumps({"rows": rows}, ensure_ascii=False), "uses_model": False}
    )
    command = [
        "docker",
        "run",
        "--name",
        f"ar09-demo-{uuid.uuid4()}",
        "--rm",
        "--interactive",
        "--init",
        "--user",
        "10001:10001",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "256",
        "--memory",
        "4g",
        "--cpus",
        "4",
        "--network",
        "none",
        "--log-driver",
        "none",
        "--workdir",
        "/tmp",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=512m,uid=10001,gid=10001",
        "--mount",
        f"type=bind,source={solver.resolve()},target=/candidate,readonly",
        image,
    ]
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command, input=task.encode("utf-8"), capture_output=True, timeout=timeout
        )
    except FileNotFoundError:
        sys.exit(
            "docker не найден: демо запускает модель в образе arena-ar09-runner "
            "(см. case/harness/README.md)."
        )
    except subprocess.TimeoutExpired:
        sys.exit(f"решатель не завершился за {timeout:.0f} с")
    elapsed = time.monotonic() - started
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace")[-400:]
        sys.exit(f"решатель завершился с кодом {proc.returncode}: {tail}")
    result = json.loads(proc.stdout)
    return json.loads(result["answer"]), elapsed


def baseline_predictions(rows: list[dict]) -> dict:
    params = json.loads((ROOT / "case/ways/baseline/params.json").read_text(encoding="utf-8"))
    constant = {"pred": params["pred"], "lo": params["lo"], "hi": params["hi"]}
    return {row["id"]: constant for row in rows}


def score(rows: list[dict], reference: dict, predictions: dict) -> dict:
    """Метрика ar09-quantile-v1 ровно теми же score.py и aggregate.py, что и в арене."""
    score_module = load_module("score", ROOT / "case/metric/score.py")
    aggregate = load_module("aggregate", ROOT / "case/metric/aggregate.py")
    example = {
        "id": "demo",
        "input": json.dumps({"rows": rows}, ensure_ascii=False),
        "reference": json.dumps({"output_tokens": reference}, ensure_ascii=False),
    }
    statistics = score_module.evaluate(example, json.dumps(predictions))
    total = aggregate.combine({"results": [{"example_id": "demo", "statistics": statistics}]})
    n = statistics["rows"]
    return {
        "score": total,
        "mae": statistics["mae_sum"] / n,
        "coverage": statistics["coverage_sum"] / n,
        "width": statistics["width_sum"] / n,
        "valid_rows": statistics["valid_rows"],
        "rows": n,
    }


def cmd_models(_: argparse.Namespace) -> None:
    print("\n".join(MODELS))


def cmd_predict(args: argparse.Namespace) -> None:
    if args.rows:
        rows = json.loads(Path(args.rows).read_text(encoding="utf-8"))["rows"]
    else:
        if args.prompt_file:
            text = Path(args.prompt_file).read_text(encoding="utf-8").strip()
        else:
            text = args.prompt
        if args.model not in MODELS:
            sys.exit(f"неизвестная модель {args.model!r}; список: python3 demo/predict.py models")
        tokens = args.input_tokens or estimate_tokens(text)
        rows = [{"id": "row-1", "prompt": text, "model": args.model, "input_tokens": tokens}]
    solver = find_solver(args.solver)
    answer, elapsed = run_solver(solver, rows, args.image, args.timeout)
    if args.output:
        Path(args.output).write_text(
            json.dumps(answer, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(
        f"модель: снимок {solver.name} · образ {args.image} · {len(rows)} строк(и) · "
        f"{elapsed:.1f} с"
    )
    print(f"{'id':<10} {'input_tokens':>12} {'pred':>7} {'lo (10%)':>9} {'hi (90%)':>9}   интервал")
    for row in rows:
        pred = answer[row["id"]]
        print(
            f"{row['id']:<10} {row['input_tokens']:>12} {pred['pred']:>7.0f} "
            f"{pred['lo']:>9.0f} {pred['hi']:>9.0f}   [{pred['lo']:.0f}; {pred['hi']:.0f}]"
        )
    if not args.rows and not args.input_tokens:
        print(
            "input_tokens оценён по числу символов; для точного значения передайте --input-tokens."
        )


def cmd_score(args: argparse.Namespace) -> None:
    rows = json.loads(Path(args.rows).read_text(encoding="utf-8"))["rows"]
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))["output_tokens"]
    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    result = score(rows, reference, predictions)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    valid = result["valid_rows"] == result["rows"]
    print("проверка формата: " + ("все строки валидны" if valid else "есть невалидные строки"))
    sys.exit(0 if valid else 1)


def cmd_demo(args: argparse.Namespace) -> None:
    path = ROOT / "case/dataset/data" / f"castillo.{args.split}.jsonl"
    if not path.is_file():
        sys.exit(f"нет {path}: соберите данные командой python3 case/dataset/generate.py")
    with path.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    records = random.Random(args.seed).sample(records, args.n)
    rows = [{"id": rec["id"], **rec["input"]} for rec in records]
    reference = {rec["id"]: rec["reference"]["output_tokens"] for rec in records}
    solver = find_solver(args.solver)
    answer, elapsed = run_solver(solver, rows, args.image, args.timeout)
    model = score(rows, reference, answer)
    base = score(rows, reference, baseline_predictions(rows))
    if args.save:  # файлы для пошаговой проверки: predict --rows … --output …, затем score
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        saved = {
            "rows.json": {"rows": rows},
            "reference.json": {"output_tokens": reference},
            "predictions-e18.json": answer,
            "predictions-baseline.json": baseline_predictions(rows),
        }
        for name, obj in saved.items():
            (out / name).write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"сохранено в {out}: {', '.join(saved)}")
    print(
        f"Демо: {args.n} случайных строк {args.split} (seed {args.seed}), снимок {solver.name}, "
        f"{elapsed:.1f} с"
    )
    print(f"{'':<26}{'score':>9}{'MAE':>9}{'покрытие':>10}{'ширина':>9}")
    for name, res in (("baseline (квантили train)", base), ("e18 (выращенная модель)", model)):
        print(
            f"{name:<26}{res['score']:>9.4f}{res['mae']:>9.4f}{res['coverage']:>10.3f}"
            f"{res['width']:>9.3f}"
        )
    print(
        f"\n{'модель':<22}{'истинные длины':>22}{'e18: pred [lo; hi]':>26}{'baseline [lo; hi]':>22}"
        "  запрос"
    )
    for rec in records[: args.show]:
        pred, ref = answer[rec["id"]], rec["reference"]["output_tokens"]
        name = rec["input"]["model"].split("/")[-1].replace("-Instruct", "")[:21]
        truth = f"{min(ref)}–{max(ref)}"
        guess = f"{pred['pred']:.0f} [{pred['lo']:.0f}; {pred['hi']:.0f}]"
        excerpt = re.sub(r"\s+", " ", rec["input"]["prompt"])[:44]
        print(f"{name:<22}{truth:>22}{guess:>26}{'[59; 779]':>22}  {excerpt}")
    verdict = "модель лучше" if model["score"] < base["score"] else "модель не лучше"
    print(
        f"\nпроверка метрикой: score e18 {model['score']:.4f} против baseline {base['score']:.4f} "
        f"→ {verdict}"
    )
    passed = model["valid_rows"] == model["rows"] and model["score"] < base["score"]
    sys.exit(0 if passed else 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models").set_defaults(func=cmd_models)
    predict = sub.add_parser("predict", help="прогноз для текста или батча строк")
    predict.add_argument("prompt", nargs="?", help="текст запроса")
    predict.add_argument("--prompt-file")
    predict.add_argument("--rows", help='JSON {"rows": [...]} в формате арены')
    predict.add_argument("--model", default=MODELS[0])
    predict.add_argument("--input-tokens", type=int)
    predict.add_argument("--output")
    predict.add_argument("--solver")
    predict.add_argument("--image", default=DEFAULT_IMAGE)
    predict.add_argument("--timeout", type=float, default=600)
    predict.set_defaults(func=cmd_predict)
    scorer = sub.add_parser("score", help="проверка ответа метрикой ar09-quantile-v1")
    scorer.add_argument("--rows", required=True)
    scorer.add_argument("--reference", required=True, help='JSON {"output_tokens": {id: [длины]}}')
    scorer.add_argument("--predictions", required=True)
    scorer.set_defaults(func=cmd_score)
    demo = sub.add_parser("demo", help="случайные строки split против baseline, проверка метрикой")
    demo.add_argument("--split", choices=("public", "private", "train"), default="public")
    demo.add_argument("--n", type=int, default=40)
    demo.add_argument("--seed", type=int, default=1)
    demo.add_argument("--show", type=int, default=12)
    demo.add_argument("--save", help="каталог для строк, эталона и прогнозов (вне Git)")
    demo.add_argument("--solver")
    demo.add_argument("--image", default=DEFAULT_IMAGE)
    demo.add_argument("--timeout", type=float, default=600)
    demo.set_defaults(func=cmd_demo)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
