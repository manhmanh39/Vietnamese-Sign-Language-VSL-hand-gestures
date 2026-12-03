#!/usr/bin/env python3
"""Create a machine-readable manifest of model research checkpoints and reports."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "metadata" / "assets/metadata/research_artifacts_manifest.json"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    paths = sorted((ROOT / "research_checkpoints").rglob("*.pt"))
    reports = sorted((ROOT / "research_reports").rglob("*.json"))
    scripts = [
        "scripts/training/train_r2plus1d_viesign.py",
        "scripts/training/train_stgcn_v2_research.py",
        "scripts/training/train_multimodal_research.py",
        "scripts/training/train_rgb_crossdataset_research.py",
        "scripts/training/train_dwpose_tcn_research.py",
        "scripts/evaluation/research_benchmark_dwpose.py",
        "scripts/data/build_research_artifact_manifest.py",
    ]

    result = {
        "checkpoints": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p), "bytes": p.stat().st_size} for p in paths],
        "reports": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p), "bytes": p.stat().st_size} for p in reports],
        "scripts": [{"path": s, "sha256": sha256(ROOT / s), "bytes": (ROOT / s).stat().st_size} for s in scripts if (ROOT / s).exists()],
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoints": len(result["checkpoints"]), "reports": len(result["reports"]), "scripts": len(result["scripts"]), "manifest": str(OUT.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
