from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

torch.set_num_threads(16)


def mlp(dim: int, hidden: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.SiLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.SiLU(),
                         nn.Linear(hidden // 2, 3))


def pinball(pred: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    p, lo_d, hi_d = pred[:, 0], pred[:, 1], pred[:, 2]
    lo = p - torch.nn.functional.softplus(lo_d)
    hi = p + torch.nn.functional.softplus(hi_d)
    def rho(u, q):
        return torch.maximum(q * u, (q - 1) * u)
    loss = 2 * (rho(y - p, 0.5) + rho(y - lo, 0.1) + rho(y - hi, 0.9))
    return (loss * w).sum() / w.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-pca", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--no-knn", action="store_true")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--out", type=Path, default=common.CACHE / "mlp_oof.npy")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    d = common.load(); D, rows = d["data"], d["rows"]
    parts = []
    if not args.no_base:
        parts += [D["base"], D["onehot"], D["probas"]]
    if not args.no_knn:
        parts += [D["knn_feats"]]
    emb = D["emb"]
    if args.emb_pca > 0:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=args.emb_pca, random_state=args.seed)
        emb = svd.fit_transform(emb).astype(np.float32)
    parts.append(emb)
    X = np.concatenate(parts, axis=1).astype(np.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    y, w, ridx = D["y_flat"].astype(np.float32), D["w_flat"].astype(np.float32), D["row_flat"]
    folds = D["folds"]
    oof = np.zeros((len(rows), 3), dtype=np.float64)
    t0 = time.time()
    for fold in range(5):
        tr = np.where(folds[ridx] != fold)[0]
        te_rows = np.where(folds == fold)[0]
        te_mask = np.isin(ridx, te_rows)
        model = mlp(X.shape[1], args.hidden, args.dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        for epoch in range(args.epochs):
            perm = np.random.default_rng(args.seed + fold * 100 + epoch).permutation(len(tr))
            model.train()
            for a in range(0, len(tr), args.batch):
                b = tr[perm[a:a + args.batch]]
                xb = torch.from_numpy(X[ridx[b]])
                yb = torch.from_numpy(y[b])
                wb = torch.from_numpy(w[b])
                opt.zero_grad()
                loss = pinball(model(xb), yb, wb)
                loss.backward()
                opt.step()
            if epoch % 5 == 4:
                print(f"fold {fold} epoch {epoch} loss {loss.item():.5f} ({time.time()-t0:.0f}s)", flush=True)
        model.eval()
        with torch.no_grad():
            pred = []
            for a in range(0, len(te_rows), args.batch):
                xb = torch.from_numpy(X[te_rows[a:a + args.batch]])
                out = model(xb)
                p = out[:, 0]
                lo = p - torch.nn.functional.softplus(out[:, 1])
                hi = p + torch.nn.functional.softplus(out[:, 2])
                pred.append(torch.stack([lo, p, hi], 1).numpy())
        oof[te_rows] = np.concatenate(pred, 0)
        print(f"fold {fold} score {common.score_triples(oof[te_rows], [rows[i] for i in te_rows])}", flush=True)
    oof.sort(axis=1)
    fm = common.score_triples(oof, rows)
    print("CV", json.dumps(fm), flush=True)
    np.save(args.out, oof)
    (args.out.with_suffix(".json")).write_text(json.dumps({**fm, "args": vars(args)}, default=str, indent=2))


if __name__ == "__main__":
    main()
