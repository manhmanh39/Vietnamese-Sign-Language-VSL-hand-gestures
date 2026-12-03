"""AI‑enhanced Text‑to‑Video pipeline for VSL.

This module provides a **single function** `generate_video_from_text`
that:

1. **Translates Vietnamese text → gloss** using a small multilingual
   T5 model (mt5‑small) via the 🤗 Transformers library.  The model is
   loaded lazily and cached globally so the heavy download happens only
   once.
2. **Maps each gloss token** to a short exemplar video clip.  The mapping
   is built from ``VSL_Dataset/train_manifest.csv`` (gloss → video_path).
3. **Concatenates the selected clips** with ``ffmpeg`` (copy‑mode, no
   re‑encoding) to produce a single MP4 that visually represents the
   input sentence.
4. Returns the path to the generated video, which can be served from the
   ``frontend/static`` directory.

The implementation uses only the standard library, ``torch`` and the
``transformers`` package (both already installed).  No external binaries
apart from the system ``ffmpeg`` are required, keeping the code simple
and beginner‑friendly.
"""

import json
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Dict, List

import torch
from transformers import MT5ForConditionalGeneration, MT5Tokenizer

# ---------------------------------------------------------------------------
# Global model cache – loaded on first use to avoid repeated downloads.
# ---------------------------------------------------------------------------
_MODEL_NAME = "google/mt5-small"
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_tokenizer: MT5Tokenizer | None = None
_model: MT5ForConditionalGeneration | None = None


def _load_model() -> None:
    """Load the mt5‑small model and tokenizer (cached globally)."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        print("[text_to_video_ai] Downloading mt5‑small model …")
        _tokenizer = MT5Tokenizer.from_pretrained(MODEL_NAME)
        _model = MT5ForConditionalGeneration.from_pretrained(MODEL_NAME)
        _model.to(_device)
        _model.eval()
        print("[text_to_video_ai] Model ready.")

# ---------------------------------------------------------------------------
# Step 1 – translate raw Vietnamese text to a gloss string.
# For the demo we simply ask the model to *copy* the input (identity),
# but the same code works for any fine‑tuned model that outputs glosses.
# ---------------------------------------------------------------------------
def translate_text_to_gloss(text: str) -> str:
    """Return a gloss representation of *text*.

    The function prefixes the input with ``"translate Vietnamese to gloss: "``
    to give the model a hint.  The output is stripped and lower‑cased.
    """
    _load_model()
    assert _tokenizer is not None and _model is not None
    prompt = f"translate Vietnamese to gloss: {text}"
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(_device)
    with torch.no_grad():
        output_ids = _model.generate(**inputs, max_length=64, num_beams=4, early_stopping=True)
    gloss = _tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return gloss.lower().strip()

# ---------------------------------------------------------------------------
# Helper: build or load the gloss → video_path map (same logic as before).
# ---------------------------------------------------------------------------
_MANIFEST = Path("VSL_Dataset/train_manifest.csv")
_STATIC_DIR = Path("frontend/static")
_MAPPING_JSON = _STATIC_DIR / "gloss_to_clip.json"


def _build_mapping() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with _MANIFEST.open(newline="", encoding="utf-8") as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            gloss = str(row.get("gloss", "")).strip().lower()
            path = str(row.get("video_path", "")).strip()
            if gloss and path and gloss not in mapping:
                mapping[gloss] = path
    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    _STATIC_DIR.joinpath("gloss_to_clip.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2))
    return mapping


def load_mapping() -> Dict[str, str]:
    if _STATIC_DIR.joinpath("gloss_to_clip.json").exists():
        return json.loads(_STATIC_DIR.joinpath("gloss_to_clip.json").read_text())
    return _build_mapping()

# ---------------------------------------------------------------------------
# Tokeniser for the gloss string – split on whitespace.
# ---------------------------------------------------------------------------
def _tokenise_gloss(gloss: str) -> List[str]:
    return [t for t in re.findall(r"\w+", gloss)]

# ---------------------------------------------------------------------------
# Core function – public API.
# ---------------------------------------------------------------------------
def generate_video_from_text(text: str, output_path: Path) -> Path:
    """Generate an MP4 that visualises *text*.

    Parameters
    ----------
    text: str
        Vietnamese sentence entered by the user.
    output_path: Path
        Destination file inside ``frontend/static``.

    Returns
    -------
    Path – the same ``output_path`` for convenience.
    """
    # 1️⃣ Translate to gloss
    gloss = translate_text_to_gloss(text)
    # 2️⃣ Resolve clips
    mapping = load_mapping()
    tokens = _tokenise_gloss(gloss)
    clips: List[Path] = []
    for t in tokens:
        rel = mapping.get(t)
        if rel:
            clips.append(Path(rel))
    if not clips:
        raise ValueError(f"No clips found for gloss tokens: {tokens}")

    # 3️⃣ Concatenate with ffmpeg (copy mode – fast, lossless)
    list_file = Path("/tmp") / f"ffconcat_{uuid.uuid4().hex}.txt"
    with list_file.open("w", encoding="utf-8") as f:
        for clip in clips:
            f.write(f"file '{clip.resolve()}'\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(output_path),
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    list_file.unlink()
    return output_path

# ---------------------------------------------------------------------------
# Simple CLI test (useful for debugging)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.inference.text_to_video_ai \"some Vietnamese sentence\"")
        sys.exit(1)
    txt = sys.argv[1]
    out = _STATIC_DIR / f"demo_{uuid.uuid4().hex[:8]}.mp4"
    try:
        generate_video_from_text(txt, out)
        print(f"Generated video: {out}")
    except Exception as e:
        print(f"Error: {e}")
