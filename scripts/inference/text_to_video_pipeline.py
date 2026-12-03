"""Simple Text → Video pipeline for the VSL demo.

This is an MVP that **does not generate new motion** but concatenates
pre‑recorded clips that correspond to each gloss token.  The pipeline
steps are:

1. **Load a gloss‑to‑clip map** – first time it is built from the
   `VSL_Dataset/train_manifest.csv` manifest (gloss → video_path).
2. **Translate the input text** to a list of gloss tokens – a very thin
   tokenizer that keeps only alphanumeric words and lower‑cases them.
3. **Select a clip for each token**; if a token has no clip we simply
   skip it (the endpoint will error out if *no* clip matches).
4. **Concatenate the selected clips** with `ffmpeg -f concat` and write
   the result into the `frontend/static` folder so the backend can serve
   it.

The implementation uses only the standard library and the system's
`ffmpeg` binary (already available).  No external Python packages are
required, keeping the sandbox self‑contained.
"""

import csv
import json
import re
import subprocess
import uuid
from pathlib import Path
from typing import List, Dict

# ---------------------------------------------------------------------------
# Paths (relative to the repository root)
# ---------------------------------------------------------------------------
MANIFEST_CSV = Path("VSL_Dataset/train_manifest.csv")
STATIC_DIR = Path("frontend/static")
MAPPING_JSON = STATIC_DIR / "gloss_to_clip.json"

# ---------------------------------------------------------------------------
# Helper: build or load the gloss → video_path dictionary
# ---------------------------------------------------------------------------
def _build_mapping() -> Dict[str, str]:
    """Create a gloss→clip map from the training manifest.

    The manifest contains a column ``gloss`` (the VSL sign word) and a
    column ``video_path``.  We keep the *first* video we encounter for each
    distinct gloss – that gives us a deterministic, lightweight lookup.
    """
    mapping: Dict[str, str] = {}
    with MANIFEST_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gloss = str(row.get("gloss", "")).strip().lower()
            path = str(row.get("video_path", "")).strip()
            if gloss and path and gloss not in mapping:
                mapping[gloss] = path
    # Persist for faster subsequent loads
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    MAPPING_JSON.write_text(json.dumps(mapping, ensure_ascii=False, indent=2))
    return mapping


def load_mapping() -> Dict[str, str]:
    """Load the cached mapping, building it if necessary."""
    if MAPPING_JSON.exists():
        return json.loads(MAPPING_JSON.read_text())
    return _build_mapping()

# ---------------------------------------------------------------------------
# Simple text → gloss tokeniser (rule‑based, no model)
# ---------------------------------------------------------------------------
def _tokenise(text: str) -> List[str]:
    """Return a list of lowercase tokens (words) from *text*.

    For the MVP we just keep alphanumeric sequences – this matches the
    glosses present in the dataset (e.g. "bàn", "cười").
    """
    return [tok.lower() for tok in re.findall(r"\w+", text)]

# ---------------------------------------------------------------------------
# Core generation function
# ---------------------------------------------------------------------------
def generate_video_from_text(text: str, output_path: Path) -> Path:
    """Generate a concatenated video for *text*.

    Parameters
    ----------
    text: str
        Vietnamese sentence entered by the user.
    output_path: Path
        Full path where the resulting MP4 will be written.  The file is
        placed inside ``frontend/static`` so the HTTP server can serve it.

    Returns
    -------
    Path – the same ``output_path`` (for convenience).
    """
    mapping = load_mapping()
    tokens = _tokenise(text)
    # Resolve each token to a clip; keep order, drop unknown tokens
    clips: List[Path] = []
    for tok in tokens:
        clip_rel = mapping.get(tok)
        if clip_rel:
            clips.append(Path(clip_rel))
    if not clips:
        raise ValueError("No matching gloss clips found for the given text.")

    # Create a temporary ffmpeg concat list file
    list_file = Path("/tmp") / f"ffconcat_{uuid.uuid4().hex}.txt"
    with list_file.open("w", encoding="utf-8") as f:
        for clip in clips:
            # ffmpeg requires absolute paths when safe=0
            f.write(f"file '{clip.resolve()}'\n")

    # Ensure the output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Run ffmpeg – we copy streams to avoid re‑encoding latency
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
# Simple CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.inference.text_to_video_pipeline \"some vietnamese text\"")
        sys.exit(1)
    txt = sys.argv[1]
    out = STATIC_DIR / f"demo_{uuid.uuid4().hex[:8]}.mp4"
    try:
        generate_video_from_text(txt, out)
        print(f"Generated video: {out}")
    except Exception as e:
        print(f"Error: {e}")
