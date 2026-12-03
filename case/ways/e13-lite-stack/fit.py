"""Reproduce the e13-lite-stack artifacts from cases/ar09/dataset/data/castillo.train.jsonl.

The stack reuses the branch pipelines of the campaign and adds the learned weight
table and affine calibration. Reproduction runs, from the repository root with the
harness venv:

    cases/ar09/analysis/c2/common.py       frozen features, family folds, scoring
    cases/ar09/analysis/c2/knn_rich.py     26-descriptor neighbour block (e1/e4)
    cases/ar09/analysis/c2/exp_feats.py    branch OOF triples (e2, e4)
    cases/ar09/analysis/c2/exp_lgb.py      e1 branch OOF triples (--rich-knn)
    cases/ar09/analysis/c2/exp_stack.py    honest stacked OOF used for calibration
    cases/ar09/analysis/c2/build_e13.py     weights, affine tables, e1 boosters, params

The frozen kNN triple OOF is saved from the cached features, and the branch
boosters for e2/e4 are copied from the e2-dense-text-lgb and e4-allfeat-lgb
candidate directories, which were trained on the same features.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
AN = ROOT / "cases/ar09/analysis/c2"
CACHE = Path(os.environ.get("AR09_C2_CACHE", "/tmp/ar09-c2-analysis"))


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    run(str(AN / "common.py"))
    run(str(AN / "knn_rich.py"))
    run("-c", "import sys; sys.path.insert(0,'cases/ar09/analysis/c2'); "
              "import numpy as np, common; d=common.load(); "
              f"np.save('{CACHE}/knn_triples.npy', d['data']['knn_triples'])")
    run(str(AN / "exp_lgb.py"), "--rich-knn", "--emb-pca", "0", "--threads", "4",
        "--out", str(CACHE / "lgb_rich.npy"))
    for branch in ("e2-dense-text-lgb", "e4-allfeat-lgb"):
        run(str(ROOT / f"cases/ar09/analysis/c2/{'train_e2' if branch.startswith('e2') else 'train_e4'}.py"))
    run(str(AN / "exp_stack.py"),
        f"e1={CACHE}/lgb_rich.npy", f"e2={CACHE}/lgb_emb64_svd100.npy",
        f"e4={CACHE}/e4_oof.npy", f"knn={CACHE}/knn_triples.npy")
    run(str(AN / "build_e13.py"))
    print("artifacts rebuilt in", HERE)


if __name__ == "__main__":
    main()
