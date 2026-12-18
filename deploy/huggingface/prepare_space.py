"""Assemble a ready-to-push Hugging Face Space folder (Docker SDK) from this repository.

    python deploy/huggingface/prepare_space.py [--out build/hf_space] [--no-distilbert]

Copies only what the app needs: requirements, src/searchguard, configs, the two result JSON files used by
/experiments, and the model files in artifacts/serving (TF-IDF always; the DistilBERT folder unless
--no-distilbert). Large files are stored with Git LFS on Hugging Face (.gitattributes is written).
Nothing is uploaded: you push the folder yourself (docs/deployment.md).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NEEDED = ["requirements", "src/searchguard", "configs",
          "reports/results_summary.json", "reports/simulation/policy_comparison.json",
          "artifacts/serving/tfidf_lr_temperature_v1.joblib"]
DISTILBERT = "artifacts/serving/distilbert"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "hf_space"))
    ap.add_argument("--no-distilbert", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    items = NEEDED + ([] if a.no_distilbert else [DISTILBERT])
    missing = [p for p in items if not (ROOT / p).exists()]
    if missing:
        raise SystemExit("missing (build or download them first, see docs/deployment.md): " + ", ".join(missing))
    for p in items:
        src, dst = ROOT / p, out / p
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    shutil.copy2(HERE / "Dockerfile", out / "Dockerfile")
    shutil.copy2(HERE / "README.md", out / "README.md")
    (out / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.joblib filter=lfs diff=lfs merge=lfs -text\n"
                                        "tokenizer.json filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Space folder ready: {out} ({size:.0f} MB, DistilBERT {'excluded' if a.no_distilbert else 'included'})")


if __name__ == "__main__":
    main()
