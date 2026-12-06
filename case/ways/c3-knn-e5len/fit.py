"""Пересчёт артефактов кандидата c3-knn-e5len из train-данных.

Эмбеддинги уникальных промптов train моделью multilingual-e5-small из образа runner
(префикс "query: "), таблица ответов пар «запрос × модель» с их input_tokens (для ядра
длины запроса) и фолбэк-квантили. Пишет emb.npy, pairs.npz, params.json рядом с собой.
Детерминирован: inference-only кодирование, seed зафиксирован.

Запуск (harness-venv):
ARENA_MODELS_DIR=~/arena-ar09-c1-analysis/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .../cases/ar09/harness/.venv/bin/python cases/ar09/ways/c3-knn-e5len/fit.py \
  --train /home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_TRAIN = Path("/home/egor/study/agents/project/arena-main/cases/ar09/dataset/data/castillo.train.jsonl")
EMB_MODEL = "multilingual-e5-small"
EMB_PREFIX = "query: "


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="stable")
    v, cw = values[order], np.cumsum(weights[order])
    return float(v[min(np.searchsorted(cw, q * cw[-1], side="left"), len(v) - 1)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--kernel-tau", type=float, default=0.10)
    parser.add_argument("--tau-len", type=float, default=0.5)
    parser.add_argument("--a-lo", type=float, default=0.95)
    parser.add_argument("--a-hi", type=float, default=0.9)
    parser.add_argument("--max-seq", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    rows = []
    texts_by_pid: dict[str, str] = {}
    with args.train.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec["meta"]["prompt_id"]
            text = rec["input"]["prompt"]
            if pid in texts_by_pid:
                assert texts_by_pid[pid] == text
            else:
                texts_by_pid[pid] = text
            rows.append((pid, rec["input"]["model"], rec["reference"]["output_tokens"],
                         int(rec["input"]["input_tokens"])))

    prompts = sorted(texts_by_pid)
    pidx = {p: i for i, p in enumerate(prompts)}
    models = sorted({m for _, m, _, _ in rows})
    midx = {m: i for i, m in enumerate(models)}

    # Эмбеддинги уникальных промптов.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    models_dir = os.environ["ARENA_MODELS_DIR"]
    st = SentenceTransformer(os.path.join(models_dir, EMB_MODEL), device="cpu")
    st.max_seq_length = args.max_seq
    texts = [EMB_PREFIX + texts_by_pid[p] for p in prompts]
    emb = st.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False,
                    normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    emb = np.asarray(emb, dtype=np.float16)
    np.save(HERE / "emb.npy", emb)

    # Таблица пар (prompt_idx, model_idx) -> ответы и input_tokens; сортировка по (pidx, midx).
    pairs = sorted({(pidx[pid], midx[m]) for pid, m, _, _ in rows})
    outputs: dict[tuple[int, int], list[int]] = {}
    ptoks: dict[tuple[int, int], int] = {}
    for pid, m, outs, ptok in rows:  # у пары может быть две строки (склейка повторов) — объединяем
        key = (pidx[pid], midx[m])
        outputs.setdefault(key, []).extend(int(v) for v in outs)
        if key in ptoks:
            assert ptoks[key] == ptok, f"input_tokens расходится у пары {key}"
        else:
            ptoks[key] = ptok
    pidx_a = np.array([p for p, _ in pairs], dtype=np.int32)
    midx_a = np.array([m for _, m in pairs], dtype=np.int32)
    flat, offsets = [], [0]
    for key in pairs:
        flat.extend(int(v) for v in outputs[key])
        offsets.append(len(flat))
    np.savez_compressed(HERE / "pairs.npz", pidx=pidx_a, midx=midx_a,
                        offsets=np.array(offsets, dtype=np.int64),
                        values=np.array(flat, dtype=np.uint16),
                        ptok=np.array([ptoks[key] for key in pairs], dtype=np.uint32))

    # Фолбэк: квантили по модели и глобальные (взвешенные, вес ответа 1/k — как в метрике).
    def quantiles(keys_rows):
        vals, ws = [], []
        for pid, m, outs, _ in keys_rows:
            vals.extend(float(np.log1p(v)) for v in outs)
            ws.extend([1.0 / len(outs)] * len(outs))
        v, w = np.array(vals), np.array(ws)
        return [int(round(float(np.expm1(weighted_quantile(v, w, q))))) for q in (0.1, 0.5, 0.9)]

    by_model = {m: quantiles([r for r in rows if r[1] == m]) for m in models}
    params = {
        "candidate": "c3-knn-e5len", "emb_model": EMB_MODEL, "emb_prefix": EMB_PREFIX,
        "emb_max_seq": args.max_seq, "dim": int(emb.shape[1]),
        "n_prompts": len(prompts), "n_pairs": len(pairs),
        "k": args.k, "kernel_tau": args.kernel_tau, "tau_len": args.tau_len,
        "method": "pooled", "a_lo": args.a_lo, "a_hi": args.a_hi,
        "models": models, "model_quantiles_tokens": by_model,
        "global_quantiles_tokens": quantiles(rows),
        "train_source": str(args.train),
    }
    (HERE / "params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: params[k] for k in ("n_prompts", "n_pairs", "k", "tau_len",
                                             "a_lo", "a_hi", "emb_max_seq")}))


if __name__ == "__main__":
    main()
