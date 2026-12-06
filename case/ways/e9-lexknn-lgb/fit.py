"""Reproduce e9-lexknn-lgb from cases/ar09/dataset/data/castillo.train.jsonl.

Steps (repository root, harness venv):
    cases/ar09/analysis/c2/common.py        features, folds, scoring
    cases/ar09/analysis/c2/knn_rich.py      semantic 26-descriptor block
    cases/ar09/analysis/c2/knn_rich_svd.py  lexical 26-descriptor block
    cases/ar09/analysis/c2/exp_feats.py     OOF triples with --knn6 --rich --lex --pca --svd
    cases/ar09/analysis/c2/train_e6.py (e9 snapshot reuses its boosters)      boosters + affine tables + params.json

prompt_svd.npy is written by the same TF-IDF+SVD fit used by knn_rich_svd.py
(unique prompts in sorted prompt_id order, rows L2-normalised).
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
    run(str(AN / "knn_rich_svd.py"))
    run("-c", "import sys; sys.path.insert(0,'cases/ar09/analysis/c2'); "
              "import numpy as np, json, common; from sklearn.feature_extraction.text "
              "import TfidfVectorizer; d=common.load(); rows=d['rows']; "
              "comp=np.load('cases/ar09/ways/e4-allfeat-lgb/svd_components.npy').astype(np.float32); "
              "texts={}; [texts.setdefault(r['prompt_id'], r['prompt']) for r in rows]; "
              "ps=sorted(texts); vec=TfidfVectorizer(sublinear_tf=True, ngram_range=(1,2), "
              "min_df=3, max_features=300000, lowercase=True, strip_accents='unicode'); "
              "vec.fit([r['prompt'] for r in rows]); z=np.asarray(vec.transform([texts[p] for p in ps]) "
              "@ comp.T, dtype=np.float32); z/= (np.linalg.norm(z, axis=1, keepdims=True)+1e-12); "
              f"np.save('{HERE}/prompt_svd.npy', z)")
    run(str(AN / "exp_feats.py"), "--knn6", "--rich", "--lex", "--pca", "--svd",
        "--threads", "4", "--out", str(CACHE / "lex_oof.npy"))
    run(str(AN / "train_e6.py (e9 snapshot reuses its boosters)"))
    print("artifacts rebuilt in", HERE)


if __name__ == "__main__":
    main()
