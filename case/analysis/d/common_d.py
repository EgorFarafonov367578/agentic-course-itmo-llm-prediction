"""Общий код разведки направления D: kNN-OOF конфига c4 по family-фолдам.

Строит честные OOF-тройки (lo, pred, hi) в log1p для kNN-ансамбля c4
(MiniLM+bge+e5 @256 + ядро длины, k=50, tau_len=0.5, exp10) и кэширует их
в oof_knn_c4.npy + row_index.json. Соседи только из чужих фолдов.

Использует read-only артефакты направления C: cache.json, emb_ens3-ms256.npy.
Запуск (harness-venv, 4 потока, один тяжёлый процесс):
  OMP_NUM_THREADS=4 .../.venv/bin/python cases/ar09/analysis/d/common_d.py
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C_AN = Path("/home/egor/study/agents/project/arena-main-wt-c/cases/ar09/analysis/c")
B_AN = Path("/home/egor/study/agents/project/arena-main-wt-b/cases"
             "/ar09/analysis/b")
TRAIN = Path("/home/egor/study/agents/project/arena-main/cases/ar09"
             "/dataset/data/castillo.train.jsonl")
MAX_ANS = 30
KERNEL_TAU = 0.10


def fold_of_family(family: str) -> int:
    return int(hashlib.sha256(b"ar09-c1-cv:" + family.encode()).hexdigest()[:8], 16) % 5


def load_cache() -> dict:
    """Строки train в порядке файла: id, prompt_id, model, input_tokens, outputs, fold, source."""
    cache = json.loads((C_AN / "cache.json").read_text())
    rows = cache["rows"]
    prompts = cache["prompts"]
    pidx = {p: i for i, p in enumerate(prompts)}
    models = sorted({r["model"] for r in rows})
    midx = {m: i for i, m in enumerate(models)}
    # Сверка формулы фолдов по свежему чтению train не нужна: prepare.py уже считал
    # ту же формулу; при желании проверяется вызовом fold_of_family.
    return {"rows": rows, "prompts": prompts, "pidx": pidx, "models": models, "midx": midx}


def build_oof(k: int = 50, tau_len: float = 0.5,
              emb_name: str = "emb_ens3-ms256.npy") -> np.ndarray:
    """Честный 5-fold OOF kNN (как c4): (n_rows, 3) тройки в log1p, порядок строк cache.json."""
    cache = load_cache()
    rows, prompts = cache["rows"], cache["prompts"]
    pidx, models = cache["pidx"], cache["models"]
    pair, pair_tok = {}, {}
    prompt_fold = np.zeros(len(prompts), dtype=np.int64)
    for r in rows:
        key = (pidx[r["prompt_id"]], models.index(r["model"]))
        ys = np.sort(np.log1p(np.asarray(r["outputs"], dtype=np.float64)))
        pair[key] = ys
        pair_tok[key] = float(np.log1p(r["input_tokens"]))
        prompt_fold[key[0]] = r["fold"]
    emb = np.load(C_AN / emb_name).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12

    oof = np.zeros((len(rows), 3), dtype=np.float64)
    row_of_pair = {}
    for i, r in enumerate(rows):
        row_of_pair.setdefault((pidx[r["prompt_id"]], models.index(r["model"])), []).append(i)

    t0 = time.time()
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair if mm == m), dtype=np.int64)
        if len(have) == 0:
            continue
        # значения пула всей модели (один раз на модель)
        pool_values = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_base = np.zeros((len(have), MAX_ANS), dtype=np.float64)
        pool_logtok = np.zeros(len(have), dtype=np.float64)
        for i, p in enumerate(have):
            ys = pair[(int(p), m)]
            pool_values[i, :len(ys)] = ys
            pool_base[i, :len(ys)] = 1.0 / len(ys)
            pool_logtok[i] = pair_tok[(int(p), m)]
        emb_m = np.ascontiguousarray(emb[have])
        for f in range(5):
            pool_mask = prompt_fold[have] != f
            quer_mask = prompt_fold[have] == f
            pool = np.flatnonzero(pool_mask)
            quer = np.flatnonzero(quer_mask)
            if len(quer) == 0:
                continue
            sims = emb_m[quer] @ emb_m[pool].T
            kk = min(200, len(pool))
            part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            rowsort = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-rowsort, axis=1, kind="stable")
            top_pos = np.take_along_axis(part, order, axis=1)  # позиция в pool
            top_sim = np.take_along_axis(rowsort, order, axis=1)
            # --- предсказание c4: k ближайших, ядро exp10 × ядро длины
            pos = top_pos[:, :k]
            s = top_sim[:, :k].astype(np.float64)
            w = np.exp((s - s[:, :1]) / KERNEL_TAU)
            pl_logtok = pool_logtok[pool]
            dl = np.abs(pl_logtok[pos] - pool_logtok[quer][:, None])
            w = w * np.exp(-dl / tau_len)
            v = pool_values[pool][pos]
            bw = pool_base[pool][pos] * w[..., None]
            v, bw = v.reshape(len(pos), -1), bw.reshape(len(pos), -1)
            sorted_ix = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, sorted_ix, axis=1)
            cw = np.cumsum(np.take_along_axis(bw, sorted_ix, axis=1), axis=1)
            total = cw[:, -1:]
            out = []
            for q in (0.1, 0.5, 0.9):
                hit = cw >= q * total
                pp = np.where(hit.any(axis=1), hit.argmax(axis=1), vs.shape[1] - 1)
                out.append(np.take_along_axis(vs, pp[:, None], axis=1)[:, 0])
            tri = np.stack(out, axis=1)
            for j, qi in enumerate(quer):
                for i in row_of_pair[(int(have[qi]), m)]:
                    oof[i] = tri[j]
        print(f"model {m + 1}/{len(models)} done ({time.time() - t0:.0f}s)", flush=True)
    return oof


def score_triples(oof: np.ndarray, rows: list[dict]) -> dict:
    """score/mae/coverage/width по тройкам в log1p против всех записанных ответов."""
    loss_sum = mae_sum = cov_sum = width_sum = 0.0
    for i, r in enumerate(rows):
        ys = np.log1p(np.asarray(r["outputs"], dtype=np.float64))
        lo, p, hi = oof[i]
        u_lo, u_hi = ys - lo, ys - hi
        loss = float(np.mean(np.abs(ys - p)
                             + 2 * np.maximum(0.1 * u_lo, -0.9 * u_lo)
                             + 2 * np.maximum(0.9 * u_hi, -0.1 * u_hi)))
        loss_sum += loss
        mae_sum += float(np.mean(np.abs(ys - p)))
        cov_sum += float(np.mean((ys >= lo) & (ys <= hi)))
        width_sum += hi - lo
    n = len(rows)
    return {"score": loss_sum / n, "mae": mae_sum / n, "coverage": cov_sum / n,
            "width": width_sum / n, "rows": n}


def main() -> None:
    t0 = time.time()
    cache = load_cache()
    rows = cache["rows"]
    oof = build_oof()
    np.save(HERE / "oof_knn_c4.npy", oof)
    (HERE / "row_index.json").write_text(json.dumps(
        {"ids": [r["id"] for r in rows], "folds": [r["fold"] for r in rows],
         "sources": [r["source"] for r in rows],
         "models": cache["models"], "prompts": len(cache["prompts"])}))
    raw = score_triples(oof, rows)
    print("RAW", json.dumps(raw), flush=True)
    calib = {}
    for a_lo in (0.85, 0.9, 0.95):
        for a_hi in (0.85, 0.9, 0.95):
            c = oof.copy()
            c[:, 0] = c[:, 1] - a_lo * (c[:, 1] - c[:, 0])
            c[:, 2] = c[:, 1] + a_hi * (c[:, 2] - c[:, 1])
            fm = score_triples(c, rows)
            calib[f"{a_lo}/{a_hi}"] = {k: round(v, 5) for k, v in fm.items()}
    print("CALIB", json.dumps(calib), flush=True)
    (HERE / "oof_knn_c4_raw.json").write_text(json.dumps(
        {"raw": raw, "calib": calib, "config": {"k": 50, "tau_len": 0.5, "kernel_tau": 0.10},
         "seconds": time.time() - t0}, indent=2))


if __name__ == "__main__":
    main()
