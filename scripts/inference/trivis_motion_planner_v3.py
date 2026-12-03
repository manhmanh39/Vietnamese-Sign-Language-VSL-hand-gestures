#!/usr/bin/env python3
"""Plan multi-gloss TriViS motion sequences with provenance and conservative interpolation."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "adapters/trivis_sequence/v3/gloss_motion_index.json"
OUT = ROOT / "research_outputs/text_to_sign/motion_plan_v3.json"


def normalize_gloss(text):
    import unicodedata,re
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([?.!,])", r"\1", text)
    return text


def plan(gloss_sequence, view="front", crossfade_frames=8):
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    segments = []
    unsupported = []
    for position, raw_gloss in enumerate(gloss_sequence):
        gloss = normalize_gloss(raw_gloss)
        candidates = index.get(gloss, [])
        if not candidates:
            unsupported.append(gloss)
            continue
        matching_view = [candidate for candidate in candidates if candidate.get("view") == view]
        candidates = matching_view or candidates
        candidate = candidates[0]
        segments.append({
            "position": position,
            "gloss": gloss,
            "pose_key": candidate["pose_key"],
            "view": candidate["view"],
            "group": candidate["group"],
            "scene": candidate["scene"],
            "fps": candidate["fps"],
            "duration_frames": candidate["duration_frames"],
            "source_transcript": candidate["transcript"],
            "source_shard": candidate["source_shard"],
            "motion_type": "retrieved_real_pose",
        })
    if unsupported:
        return {"status": "unsupported", "supported": False, "unsupported_glosses": unsupported, "segments": segments, "crossfade_frames": crossfade_frames}
    return {"status": "supported", "supported": True, "unsupported_glosses": [], "segments": segments, "crossfade_frames": crossfade_frames}


def main():
    examples = [
        ["tôi", "lớp", "12", "học"],
        ["nước", "không có trong vocabulary"],
    ]
    result = {"plans": [{"gloss_sequence": glosses, **plan(glosses)} for glosses in examples]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
