"""Эмбеддинги уникальных train-промптов (6875) локальной моделью из образа.

Запуск (harness-venv):
ARENA_MODELS_DIR=~/arena-ar09-c1-analysis/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .../.venv/bin/python cases/ar09/analysis/c/emb.py --model all-MiniLM-L6-v2
Пишет cases/ar09/analysis/c/emb_<name>.npy (float32, 6875 x dim, порядок = cache.json["prompts"]).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

TRAIN = Path("/home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl")
HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--e5-prefix", action="store_true", help="добавить префикс 'query: ' (e5)")
    parser.add_argument("--max-seq", type=int, default=None,
                        help="переопределить max_seq_length модели (усечение промптов)")
    args = parser.parse_args()

    models_dir = os.environ.get("ARENA_MODELS_DIR", os.path.expanduser("~/arena-ar09-c1-analysis/models"))
    cache = json.loads((HERE / "cache.json").read_text())
    order = cache["prompts"]

    texts_by_pid = {}
    with TRAIN.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            pid = rec["meta"]["prompt_id"]
            text = rec["input"]["prompt"]
            if pid in texts_by_pid:
                assert texts_by_pid[pid] == text, f"разные тексты у prompt_id={pid}"
            else:
                texts_by_pid[pid] = text
    assert sorted(texts_by_pid) == order
    texts = [texts_by_pid[pid] for pid in order]
    if args.e5_prefix:
        texts = ["query: " + t for t in texts]

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(args.threads)
    model = SentenceTransformer(os.path.join(models_dir, args.model), device="cpu")
    if args.max_seq is not None:
        model.max_seq_length = args.max_seq
    emb = model.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False,
                       normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    out = HERE / f"emb_{args.model}{'_pref' if args.e5_prefix else ''}{'_ms%d' % args.max_seq if args.max_seq else ''}.npy"
    np.save(out, emb)
    print(json.dumps({"model": args.model, "shape": list(emb.shape), "out": str(out),
                      "norm_mean": float(np.linalg.norm(emb, axis=1).mean())}))


if __name__ == "__main__":
    main()
