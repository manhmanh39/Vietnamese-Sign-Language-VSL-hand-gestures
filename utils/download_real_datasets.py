#!/usr/bin/env python3
"""Download all publicly available VSL datasets listed by the user.

The script performs the following steps:
1. Installs required Python packages (huggingface_hub, kagglehub, gdown, tqdm).
2. Sets up the Kaggle API token (provided by the user).
3. Downloads each dataset using the appropriate tool:
   * Google‑Drive folders → ``gdown``
   * Hugging Face repositories → ``huggingface_hub.snapshot_download``
   * Kaggle dataset (VSL400) → ``kagglehub.dataset_download``
   * Zenodo ZIP file → ``wget``
   * GitHub repositories → ``git clone``
4. Stores everything under the ``datasets/`` directory of the project.

All downloads are executed with ``subprocess.run`` for simplicity and to keep the
script portable.  Errors are allowed to raise exceptions – the caller can catch
them if needed.
"""

import os
import subprocess
import sys
from pathlib import Path


def run(cmd: str) -> None:
    """Run a shell command, raise on failure."""
    subprocess.run(cmd, shell=True, check=True)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # ---------------------------------------------------------------------
    # 1. Install required pip packages (network required – will be run with
    #    BypassSandbox=true).
    # ---------------------------------------------------------------------
    print("Installing required Python packages …")
    run("pip install --quiet huggingface_hub kagglehub gdown tqdm")

    # ---------------------------------------------------------------------
    # 2. Set up Kaggle authentication (the token was supplied by the user).
    # ---------------------------------------------------------------------
    kaggle_token = "KGAT_27aef5af09664331233b95df411380a7"
    kaggle_dir = Path.home() / ".kaggle"
    ensure_dir(kaggle_dir)
    token_path = kaggle_dir / "access_token"
    token_path.write_text(kaggle_token)
    os.chmod(token_path, 0o600)
    print(f"Kaggle token written to {token_path}")

    # ---------------------------------------------------------------------
    # 3. Define the target root for all downloads.
    # ---------------------------------------------------------------------
    root = Path("datasets")
    ensure_dir(root)

    # ---------------------------------------------------------------------
    # 4. Helper to download a Hugging Face repository.
    # ---------------------------------------------------------------------
    from huggingface_hub import snapshot_download

    def hf_download(repo_id: str, dest: Path, revision: str = "main"):
        print(f"Downloading Hugging Face repo {repo_id} …")
        snapshot_download(repo_id=repo_id, local_dir=str(dest), revision=revision, allow_patterns="*", resume_download=True)
        print(f"  → saved to {dest}")

    # ---------------------------------------------------------------------
    # 5. Download each dataset.
    # ---------------------------------------------------------------------
    # A‑1 Multi‑VSL (Google Drive folder)
    print("Downloading Multi‑VSL (Google Drive folder) …")
    multi_vsl_dir = root / "Multi-VSL"
    ensure_dir(multi_vsl_dir)
    run(f'gdown --folder "https://drive.google.com/drive/folders/1yUU1m2hy_CjaXDDoR_6i9Y3T1XL2pD4C" -O {multi_vsl_dir}')

    # A‑2 ViSignLanguage‑Video (Hugging Face)
    hf_download("star092304/ViSignLanguage-Video", root / "ViSignLanguage-Video")

    # A‑3 SignConnect (Hugging Face)
    hf_download("Lakeserl/SignConnect", root / "SignConnect")

    # A‑4 VieSign‑10K (Zenodo ZIP)
    print("Downloading VieSign‑10K from Zenodo …")
    viezip = root / "VieSign-10K.zip"
    run(f"wget -O {viezip} 'https://zenodo.org/records/23610105/files/VieSign10K.zip?download=1'")
    # Extract the zip (optional – keep the archive as well)
    run(f"unzip -q {viezip} -d {root / 'VieSign-10K'}")

    # A‑5 VSL400 (Kaggle dataset via kagglehub)
    print("Downloading VSL400 from Kaggle via kagglehub …")
    import kagglehub
    kaggle_path = kagglehub.dataset_download("vnnoname/vsl400")
    # Move the downloaded folder into our datasets directory for consistency
    vsl400_dest = root / "VSL400"
    run(f"mv {kaggle_path} {vsl400_dest}")
    print(f"  → VSL400 moved to {vsl400_dest}")

    # B‑6 TriViS‑MediaPipe (Hugging Face – large parquet files)
    hf_download("Haloroute/TriVis-MediaPipe", root / "TriViS-MediaPipe")

    # B‑7 Multi‑VSL‑front‑skeleton (Hugging Face)
    hf_download("Tri1/Multi-VSL-front-skeleton", root / "Multi-VSL-front-skeleton")

    # B‑8 ViSignLanguage‑MediaPipe (Hugging Face)
    hf_download("Haloroute/ViSignLanguage-MediaPipe", root / "ViSignLanguage-MediaPipe")

    # C‑9 Parallel Corpus Vie‑VSL (GitHub)
    print("Cloning Parallel Corpus Vie‑VSL …")
    run(f"git clone https://github.com/BichDiep/Parallel-Corpus-Vie-VSL.git {root / 'Parallel-Corpus-Vie-VSL'}")

    # C‑10 VSL HamNoSys / SiGML (GitHub)
    print("Cloning VSL HamNoSys repository …")
    run(f"git clone https://github.com/raianrido/VSL.git {root / 'VSL-HamNoSys'}")

    # D‑12 KVSL (Google Drive folder)
    print("Downloading KVSL (Google Drive folder) …")
    kvsl_dir = root / "KVSL"
    ensure_dir(kvsl_dir)
    run(f'gdown --folder "https://drive.google.com/drive/folders/1Qhx6PEqhFTYbGtkwnM53A5yad-WPO08u" -O {kvsl_dir}')

    # D‑15 ViSL‑News (Hugging Face – text only)
    hf_download("kha2612/ViSL-News", root / "ViSL-News")

    print("All downloads completed successfully.")

if __name__ == "__main__":
    main()
