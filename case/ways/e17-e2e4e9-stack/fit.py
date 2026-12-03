"""Reproduce e17-e2e4e9-stack from the frozen e2b, e4 and e9 branch artifacts."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = Path(os.environ.get("AR09_C2_CACHE", "/tmp/ar09-c2-analysis"))
BRANCHES = {"e2": "e2-dense-text-lgb", "e4": "e4-allfeat-lgb", "e9": "e9-lexknn-lgb"}


def main() -> None:
    missing = [str(CACHE / name) for name in
               ("lgb_emb64_svd100.npy", "e4_oof.npy", "lex_oof.npy",
                "stack_e2e4e9.npy") if not (CACHE / name).exists()]
    if missing:
        raise SystemExit("rebuild branches and e2b+e4+e9 OOF stack first, missing: "
                         + ", ".join(missing))
    for branch, directory in BRANCHES.items():
        source = ROOT / "cases/ar09/ways" / directory
        for name in ("emb.npy", "pairs.npz", "vocab.json", "idf.npy", "coef.npy",
                     "intercept.npy", "runtime.py", "pca_components.npy",
                     "svd_components.npy", "prompt_svd.npy"):
            if (source / name).exists() and not (HERE / name).exists():
                (HERE / name).write_bytes((source / name).read_bytes())
        for quantile in ("lo", "pred", "hi"):
            (HERE / f"model_{branch}_{quantile}.txt").write_bytes(
                (source / f"model_{quantile}.txt").read_bytes())
    subprocess.run([sys.executable, str(ROOT / "cases/ar09/analysis/c2/build_stack3.py"),
                    "e17-e2e4e9-stack"], check=True, cwd=ROOT)
    print("params.json rebuilt in", HERE)


if __name__ == "__main__":
    main()
