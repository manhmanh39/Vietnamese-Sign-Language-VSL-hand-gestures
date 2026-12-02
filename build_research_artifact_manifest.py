#!/usr/bin/env python3
"""Create a machine-readable manifest of model research checkpoints and reports."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_artifacts_manifest.json"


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
        "train_r2plus1d_viesign.py",
        "train_stgcn_v2_research.py",
        "train_multimodal_research.py",
        "train_rgb_crossdataset_research.py",
        "train_dwpose_tcn_research.py",
        "research_benchmark_dwpose.py",
        "build_research_artifact_manifest.py",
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
