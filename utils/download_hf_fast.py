#!/usr/bin/env python3
"""Fast Hugging Face dataset downloader.
Requires a valid HF token exported as HF_TOKEN.
"""

import os, sys
from pathlib import Path
from huggingface_hub import snapshot_download

def log(msg: str) -> None:
    print(f"[download_hf_fast] {msg}", flush=True)

def hf_fast_download(repo_id: str, dest: Path) -> None:
    """Download a Hugging Face dataset repo.
    Parameters
    ----------
    repo_id: str
        The full repo identifier, e.g. "Haloroute/TriViS-MediaPipe".
    dest: Path
        Destination directory under VSL_Dataset.
    """
    dest.mkdir(parents=True, exist_ok=True)
    log(f"HF download `{repo_id}` → `{dest}` (default parallel workers)")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=dest,
        local_dir_use_symlinks=False,
        force_download=False,
    )
    log("Download finished")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: scripts/data/download_hf_fast.py <repo_id>")
        sys.exit(1)
    repo = sys.argv[1]
    out = Path(__file__).resolve().parents[1] / "VSL_Dataset" / repo.split('/')[-1]
    hf_fast_download(repo, out)
