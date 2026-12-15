"""Download the pinned ESCI files and verify their SHA-256 hashes.

Idempotent: a file that already exists with the right hash is not downloaded again.
A file with the wrong size or hash is deleted and downloaded from scratch
(resuming a partial download through a proxy produced a corrupt file once).

Run:  python -m searchguard.esci.download
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import yaml

from searchguard.esci.source import FILES
from searchguard.paths import CONFIGS, resolve


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def is_valid(path: Path, spec: dict) -> bool:
    if not path.exists():
        return False
    if spec["bytes"] is not None and path.stat().st_size != spec["bytes"]:
        return False
    return sha256(path) == spec["sha256"]


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.replace(dest)


def download(raw_dir: Path) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, spec in FILES.items():
        dest = raw_dir / name
        if is_valid(dest, spec):
            status[name] = "present, hash verified"
            continue
        dest.unlink(missing_ok=True)
        print(f"downloading {name} ...")
        fetch(spec["url"], dest)
        if not is_valid(dest, spec):
            raise RuntimeError(f"{name}: hash mismatch after download; refusing to continue")
        status[name] = "downloaded, hash verified"
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "esci_us_small_dev.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for k, v in download(resolve(cfg["paths"]["raw_dir"])).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
