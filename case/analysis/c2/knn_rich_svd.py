from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
THRESHOLDS = (3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)


def main() -> None:
    d = common.load(); rows = d["rows"]; D = d["data"]
    folds = D["folds"]
    sources = d["meta"]["sources"]; models = d["meta"]["models"]
    model_ix = {m: i for i, m in enumerate(models)}
    prompts_sorted = sorted({r["prompt_id"] for r in rows})
    pidx = {p: i for i, p in enumerate(prompts_sorted)}
    texts = {}
    for r in rows:
        texts.setdefault(r["prompt_id"], r["prompt"])
    comp = np.load(common.ROOT / "cases/ar09/ways/e4-allfeat-lgb/svd_components.npy").astype(np.float32)
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts_all = {}
    for r in rows:
        texts_all.setdefault(r["prompt_id"], r["prompt"])
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300000,
                          lowercase=True, strip_accents="unicode")
    vec.fit([r["prompt"] for r in rows])
    tf = vec.transform([texts_all[p] for p in prompts_sorted])
    z = np.asarray(tf @ comp.T, dtype=np.float32)
    z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    emb = z
    pairs = np.load(common.D5 / "pairs.npz")
    pid = pairs["pidx"].astype(np.int64); mid = pairs["midx"].astype(np.int64)
    off = pairs["offsets"].astype(np.int64); val = pairs["values"]
    ptok = np.log1p(pairs["ptok"].astype(np.float64)); psrc = pairs["psrc"].astype(np.int64)
    pair_vals, pair_tok, pair_src = {}, {}, {}
    for j in range(len(pid)):
        key = (int(pid[j]), int(mid[j]))
        pair_vals[key] = np.sort(np.log1p(val[off[j]:off[j+1]].astype(np.float64)))
        pair_tok[key] = float(ptok[j]); pair_src[key] = int(psrc[j])
    probas = D["probas"]
    prompt_fold = np.zeros(len(prompts_sorted), dtype=np.int64)
    row_proba, row_of_pair = {}, {}
    for i, r in enumerate(rows):
        key = (pidx[r["prompt_id"]], model_ix[r["model"]])
        prompt_fold[key[0]] = r["fold"]
        row_proba.setdefault(key, probas[i])
        row_of_pair[key] = i
    feats = np.zeros((len(rows), 4 + len(QUANTILES) + len(THRESHOLDS) + 8), dtype=np.float32)
    t0 = time.time()
    for m in range(len(models)):
        have = np.array(sorted(p for (p, mm) in pair_vals if mm == m), dtype=np.int64)
        pv = np.zeros((len(have), common.MAX_ANS)); pb = np.zeros_like(pv)
        pl = np.zeros(len(have)); ps = np.zeros(len(have), dtype=np.int64)
        for i, p in enumerate(have):
            ys = pair_vals[(int(p), m)]; pv[i, :len(ys)] = ys; pb[i, :len(ys)] = 1 / len(ys)
            pl[i] = pair_tok[(int(p), m)]; ps[i] = pair_src[(int(p), m)]
        em = np.ascontiguousarray(emb[have])
        for fold in range(5):
            pool = np.flatnonzero(prompt_fold[have] != fold)
            quer = np.flatnonzero(prompt_fold[have] == fold)
            if not len(quer) or not len(pool):
                continue
            sims = em[quer] @ em[pool].T
            kk = min(200, len(pool))
            part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            rs = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-rs, axis=1, kind="stable")
            pos = np.take_along_axis(part, order, axis=1)[:, :common.K]
            s = np.take_along_axis(rs, order, axis=1)[:, :common.K].astype(np.float64)
            w = np.exp((s - s[:, :1]) / common.KERNEL_TAU)
            dl = np.abs(pl[pool][pos] - pl[quer][:, None])
            wf = w * np.exp(-dl / common.TAU_LEN)
            qp = np.stack([row_proba[(int(have[q]), m)] for q in quer])
            match = np.take_along_axis(qp, ps[pool][pos], axis=1)
            wf = wf * match ** common.SRC_EXP
            v = pv[pool][pos]; bw = pb[pool][pos] * wf[..., None]
            v = v.reshape(len(pos), -1); bw = bw.reshape(len(pos), -1)
            o2 = np.argsort(v, axis=1, kind="stable")
            vs = np.take_along_axis(v, o2, axis=1)
            cw = np.cumsum(np.take_along_axis(bw, o2, axis=1), axis=1)
            total = cw[:, -1:]
            mean = (vs * np.take_along_axis(bw, o2, axis=1)).sum(1) / total[:, 0]
            var = (((vs - mean[:, None]) ** 2) * np.take_along_axis(bw, o2, axis=1)).sum(1) / total[:, 0]
            sd = np.sqrt(np.maximum(var, 1e-9))
            skew = (((vs - mean[:, None]) ** 3) * np.take_along_axis(bw, o2, axis=1)).sum(1) / total[:, 0] / sd ** 3
            kurt = (((vs - mean[:, None]) ** 4) * np.take_along_axis(bw, o2, axis=1)).sum(1) / total[:, 0] / sd ** 4
            qv = np.zeros((len(pos), len(QUANTILES)))
            for a, q in enumerate(QUANTILES):
                hit = cw >= q * total
                pp = np.where(hit.any(1), hit.argmax(1), vs.shape[1] - 1)
                qv[:, a] = np.take_along_axis(vs, pp[:, None], axis=1)[:, 0]
            frac = np.stack([(vs <= t).astype(float).mean(1) for t in THRESHOLDS], 1)
            extra = np.stack([s[:, 0], s.mean(1), s.std(1), wf.mean(1), dl.mean(1),
                              match.mean(1), match.max(1), wf.sum(1)], 1)
            block = np.concatenate([mean[:, None], sd[:, None], skew[:, None], kurt[:, None],
                                    qv, frac, extra], 1)
            for a, q in enumerate(quer):
                feats[row_of_pair[(int(have[q]), m)]] = block[a]
        print(f"model {models[m]} done ({time.time()-t0:.0f}s)", flush=True)
    names = (["knn_mean", "knn_sd", "knn_skew", "knn_kurt"]
             + [f"knn_q{int(q*100)}" for q in QUANTILES]
             + [f"knn_frac_le_{t}" for t in THRESHOLDS]
             + ["knn_top1", "knn_sim_mean", "knn_sim_std", "knn_w_mean",
                "knn_dlog_mean", "knn_match_mean", "knn_match_max", "knn_w_sum"])
    np.savez_compressed(common.CACHE / "knn_rich_svd.npz", feats=feats, names=names)
    print("saved", feats.shape, flush=True)


if __name__ == "__main__":
    main()
