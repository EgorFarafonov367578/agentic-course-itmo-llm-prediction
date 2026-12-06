"""Скачивает закреплённые модели эмбеддингов в образ runner на этапе сборки.

Ревизия каждой модели — полный SHA коммита Hugging Face из models.json. Берутся safetensors-веса,
конфигурация и токенизатор; дубли весов в других форматах (bin, h5, onnx, openvino) не нужны.
Рядом с моделями пишется models.json с репозиторием, ревизией и лицензией.
"""
import argparse
import json
import re
from pathlib import Path

from huggingface_hub import snapshot_download

ALLOW = ["*.json", "*.txt", "*.model", "model.safetensors", "README.md"]
IGNORE = ["onnx/*", "openvino/*", ".eval_results/*"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    models = json.loads(arguments.config.read_text())
    for name, model in models.items():
        if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError(f"{name}: revision must be a full commit SHA")
        target = arguments.output / name
        snapshot_download(model["repo"], revision=model["revision"], local_dir=target,
                          allow_patterns=ALLOW, ignore_patterns=IGNORE)
        if not (target / "model.safetensors").is_file():
            raise ValueError(f"{name}: model.safetensors is missing")
    (arguments.output / "models.json").write_text(json.dumps(models, indent=2) + "\n")


if __name__ == "__main__":
    main()
