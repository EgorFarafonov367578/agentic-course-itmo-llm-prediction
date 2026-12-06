from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

MODELS_DIR = Path(os.environ.get("ARENA_MODELS_DIR", str(Path.home() / "arena-ar09-c1-analysis/models")))
torch.set_num_threads(int(os.environ.get("FT_THREADS", "4")))


class Head(nn.Module):
    def __init__(self, hidden: int, n_models: int, n_numeric: int):
        super().__init__()
        self.model_emb = nn.Embedding(n_models, 16)
        self.num = nn.Sequential(nn.Linear(n_numeric, 32), nn.SiLU())
        self.mlp = nn.Sequential(nn.Linear(hidden + 16 + 32, 256), nn.SiLU(),
                                 nn.Dropout(0.1), nn.Linear(256, 3))

    def forward(self, pooled, model_ix, numeric):
        return self.mlp(torch.cat([pooled, self.model_emb(model_ix), self.num(numeric)], 1))


def pinball(out, y):
    p = out[:, 0]
    lo = p - torch.nn.functional.softplus(out[:, 1])
    hi = p + torch.nn.functional.softplus(out[:, 2])
    def rho(u, q):
        return torch.maximum(q * u, (q - 1) * u)
    return (2 * (rho(y[:, 0] - p, 0.5) + rho(y[:, 1] - lo, 0.1) + rho(y[:, 2] - hi, 0.9))).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--freeze-layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", type=Path, default=common.CACHE / "ft_oof.npy")
    args = ap.parse_args()
    torch.manual_seed(17)
    d = common.load(); D, rows = d["data"], d["rows"]
    folds = D["folds"]
    models = d["meta"]["models"]; model_ix = {m: i for i, m in enumerate(models)}
    prompts = sorted({r["prompt_id"] for r in rows}); pidx = {p: i for i, p in enumerate(prompts)}
    texts = {}
    for r in rows:
        texts.setdefault(r["prompt_id"], r["prompt"])
    tok = AutoTokenizer.from_pretrained(str(MODELS_DIR / "all-MiniLM-L6-v2"))
    enc = tok([texts[p] for p in prompts], padding="max_length", truncation=True,
              max_length=args.max_len, return_tensors="np")
    input_ids = torch.from_numpy(enc["input_ids"]).long()
    attn = torch.from_numpy(enc["attention_mask"]).long()
    prompt_ix = np.array([pidx[r["prompt_id"]] for r in rows])
    midx = np.array([model_ix[r["model"]] for r in rows])
    numeric = np.concatenate([D["base"], D["probas"]], 1).astype(np.float32)
    numeric = (numeric - numeric.mean(0)) / (numeric.std(0) + 1e-6)
    y = np.zeros((len(rows), 3), dtype=np.float32)
    for i, r in enumerate(rows):
        y[i] = np.quantile(np.log1p(np.asarray(r["outputs"], float)), [0.1, 0.5, 0.9])
    base = AutoModel.from_pretrained(str(MODELS_DIR / "all-MiniLM-L6-v2"))
    if args.freeze_layers > 0:
        for p in base.parameters():
            p.requires_grad = False
        for layer in base.encoder.layer[-args.freeze_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in base.pooler.parameters():
            p.requires_grad = True
    head = Head(base.config.hidden_size, len(models), numeric.shape[1])
    params = [p for p in base.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW([{"params": [p for p in base.parameters() if p.requires_grad], "lr": args.lr},
                             {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    tr = np.where(folds != args.fold)[0]
    te = np.where(folds == args.fold)[0]
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = np.random.default_rng(17 + epoch).permutation(len(tr))
        base.train(); head.train()
        for a in range(0, len(tr), args.batch):
            b = tr[perm[a:a + args.batch]]
            out = base(input_ids=input_ids[prompt_ix[b]], attention_mask=attn[prompt_ix[b]]).last_hidden_state[:, 0]
            pred = head(out, torch.from_numpy(midx[b]), torch.from_numpy(numeric[b]))
            loss = pinball(pred, torch.from_numpy(y[b]))
            opt.zero_grad(); loss.backward(); opt.step()
            if (a // args.batch) % 200 == 0:
                print(f"fold {args.fold} epoch {epoch} step {a//args.batch}/{len(tr)//args.batch} loss {loss.item():.5f} ({time.time()-t0:.0f}s)", flush=True)
    base.eval(); head.eval()
    preds = []
    with torch.no_grad():
        for a in range(0, len(te), 128):
            b = te[a:a + 128]
            out = base(input_ids=input_ids[prompt_ix[b]], attention_mask=attn[prompt_ix[b]]).last_hidden_state[:, 0]
            o = head(out, torch.from_numpy(midx[b]), torch.from_numpy(numeric[b]))
            p = o[:, 0]; lo = p - torch.nn.functional.softplus(o[:, 1]); hi = p + torch.nn.functional.softplus(o[:, 2])
            preds.append(torch.stack([lo, p, hi], 1).numpy())
    pred = np.concatenate(preds, 0); pred.sort(axis=1)
    print("score", common.score_triples(pred, [rows[i] for i in te]), flush=True)
    np.save(args.out, pred)


if __name__ == "__main__":
    main()
