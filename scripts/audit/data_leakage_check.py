# Data Leakage Checker for VSL Dataset

"""Utility script to detect potential data leakage between train/val/test
splits of the VSL dataset.

The repository currently stores three manifest CSV files under
`pilot_dataset_229_videos/`:
- `train_manifest.csv`
- `val_manifest.csv`
- `test_manifest.csv`

Each row contains a `sample_id` (unique video identifier) and a
`label_idx` (class index).  For continuous‑sign datasets we also have a
`gloss` column which represents the annotated gloss sequence.

Leakage can happen when the *same sentence* (or gloss sequence) appears
in more than one split, even if the video files differ (e.g., different
camera angle).  This script:

1. Loads the three CSV files.
2. Extracts a canonical identifier for the underlying sentence:
   - If a `gloss` column exists, we use the normalized gloss string.
   - Otherwise we fall back to the `label_idx` combined with `sample_id`.
3. Reports any identifiers that appear in multiple splits.
4. Optionally writes a cleaned split configuration that enforces
   *sentence‑wise* partitioning, keeping all camera angles of a sentence
   together.

Usage:
```bash
python3 -m scripts.audit.data_leakage_check
```
The script prints a summary and, if leakage is found, writes a JSON file
`clean_split.json` that can be used by the training pipeline.
"""

import csv
import json
import pathlib
from collections import defaultdict
from typing import Dict, List, Set

# ---------------------------------------------------------------
# Paths – adjust if your repository layout changes
# ---------------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_DIR = BASE_DIR / "pilot_dataset_229_videos"
TRAIN_CSV = MANIFEST_DIR / "train_manifest.csv"
VAL_CSV = MANIFEST_DIR / "val_manifest.csv"
TEST_CSV = MANIFEST_DIR / "test_manifest.csv"

# ---------------------------------------------------------------
# Helper to read a manifest and return a mapping {sentence_key: [row]}
# ---------------------------------------------------------------
def read_manifest(csv_path: pathlib.Path) -> Dict[str, List[Dict[str, str]]]:
    mapping: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalise gloss if present, otherwise fallback to label_idx
            gloss = row.get("gloss", "").strip().lower()
            if gloss:
                key = gloss
            else:
                # Use label index + sample id as a crude identifier
                key = f"label{row.get('label_idx','?')}_sample{row.get('sample_id','?')}"
            mapping[key].append(row)
    return mapping

# ---------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------
def main():
    splits = {
        "train": read_manifest(TRAIN_CSV),
        "val": read_manifest(VAL_CSV),
        "test": read_manifest(TEST_CSV),
    }

    # Invert to see which splits contain each key
    key_to_splits: Dict[str, Set[str]] = defaultdict(set)
    for split_name, mapping in splits.items():
        for key in mapping.keys():
            key_to_splits[key].add(split_name)

    # Find leakage (key appears in >=2 splits)
    leaked_keys = {k: v for k, v in key_to_splits.items() if len(v) > 1}
    if leaked_keys:
        print(f"⚠️ Found {len(leaked_keys)} sentence/gloss identifiers appearing in multiple splits:")
        for key, where in list(leaked_keys.items())[:20]:
            print(f"  - '{key}' in {sorted(where)}")
        if len(leaked_keys) > 20:
            print("  … (truncated)")
    else:
        print("✅ No leakage detected – each sentence/gloss is unique per split.")

    # -----------------------------------------------------------------
    # Optionally produce a clean split JSON that groups all angles of a
    # sentence together and assigns them to a single split (train/val/test)
    # using a simple round‑robin strategy.
    # -----------------------------------------------------------------
    cleaned: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}
    assign_cycle = ["train", "val", "test"]
    idx = 0
    for key, rows in sorted(key_to_splits.items()):
        target_split = assign_cycle[idx % 3]
        cleaned[target_split].extend(rows)
        idx += 1

    out_path = BASE_DIR / "clean_split.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"🗒 Clean split written to {out_path}")

if __name__ == "__main__":
    main()
