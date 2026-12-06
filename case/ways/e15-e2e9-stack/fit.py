"""Reproduce e15-e2e9-stack from cases/ar09/dataset/data/castillo.train.jsonl.

The candidate reuses the frozen artifacts of e2b-dense-text-lgb (dense PCA+SVD
text block with kNN features) and e9-lexknn-lgb (semantic and lexical neighbour
views), so the reproducing steps are: rebuild both branches, then refit the
blend calibration.

    cases/ar09/analysis/c2/build_e15.py  blend OOF + honest per-fold affine CV
                                         + deployment tables + params.json

Branch artifacts are copied from the two candidate directories; nothing is
retrained here. Run from the repository root with the harness venv:
    python cases/ar09/ways/e2-dense-text-lgb/fit.py
    python cases/ar09/ways/e9-lexknn-lgb/fit.py
    python cases/ar09/ways/e15-e2e9-stack/fit.py
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUILD = ROOT / "cases/ar09/analysis/c2/build_e15.py"
CACHE = Path(os.environ.get("AR09_C2_CACHE", "/tmp/ar09-c2-analysis"))


def main() -> None:
    missing = [str(CACHE / n) for n in ("lgb_rich.npy", "lex_oof.npy")
               if not (CACHE / n).exists()]
    if missing:
        raise SystemExit("rebuild branches first, missing: " + ", ".join(missing))
    for branch in ("e2-dense-text-lgb", "e9-lexknn-lgb"):
        for name in ("emb.npy", "pairs.npz", "vocab.json", "idf.npy", "coef.npy",
                     "intercept.npy", "runtime.py", "pca_components.npy",
                     "svd_components.npy", "prompt_svd.npy"):
            src = ROOT / "cases/ar09/ways" / branch / name
            if src.exists() and not (HERE / name).exists():
                (HERE / name).write_bytes(src.read_bytes())
    for n in ("lo", "pred", "hi"):
        (HERE / f"model_e1_{n}.txt").write_bytes(
            (ROOT / "cases/ar09/ways/e2-dense-text-lgb" / f"model_{n}.txt").read_bytes())
        (HERE / f"model_e6_{n}.txt").write_bytes(
            (ROOT / "cases/ar09/ways/e9-lexknn-lgb" / f"model_{n}.txt").read_bytes())
    subprocess.run([sys.executable, str(BUILD)], check=True, cwd=ROOT)
    print("params.json rebuilt in", HERE)


if __name__ == "__main__":
    main()
