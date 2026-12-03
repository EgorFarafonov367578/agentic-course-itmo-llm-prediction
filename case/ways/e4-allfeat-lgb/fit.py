"""Reproduce the e4-allfeat-lgb artifacts from cases/ar09/dataset/data/castillo.train.jsonl.

The candidate keeps the frozen control artifacts (embeddings, pair table, source
classifier, kNN hyperparameters, vocabulary/idf) and adds PCA64 + SVD100 plus the
26-descriptor neighbour block. Reproduction reuses the campaign analysis modules in
this repository, which is the exact pipeline that produced the shipped files:

    cases/ar09/analysis/c2/common.py      frozen features, family folds, scoring
    cases/ar09/analysis/c2/knn_rich.py    26-descriptor neighbour block
    cases/ar09/analysis/c2/exp_feats.py   5-fold OOF triples for the exact feature set
    cases/ar09/analysis/c2/train_e4.py    final boosters + affine tables + params.json

Run from the repository root with the harness venv (has lightgbm/sklearn):
    cases/ar09/harness/.venv/bin/python cases/ar09/ways/e4-allfeat-lgb/fit.py

Environment: AR09_C2_CACHE (feature cache, default /tmp/ar09-c2-analysis),
AR09_D5 (control snapshot, default /tmp/ar09-c2-control-check). The OOF triples are
required by train_e4.py and are written to $AR09_C2_CACHE/e4_oof.npy.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
AN = ROOT / "cases/ar09/analysis/c2"
CACHE = Path(os.environ.get("AR09_C2_CACHE", "/tmp/ar09-c2-analysis"))
CACHE.mkdir(parents=True, exist_ok=True)


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def main() -> None:
    run(str(AN / "common.py"))
    run(str(AN / "knn_rich.py"))
    run(str(AN / "exp_feats.py"), "--knn6", "--rich", "--pca", "--svd",
        "--threads", "4", "--out", str(CACHE / "e4_oof.npy"))
    run(str(AN / "train_e4.py"))
    print("artifacts rebuilt in", HERE)


if __name__ == "__main__":
    main()
