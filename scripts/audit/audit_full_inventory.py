import os
import hashlib
import csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path.cwd()
OUT = ROOT / "audit_reports"
OUT.mkdir(exist_ok=True)

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
META_EXT = {
    ".csv", ".json", ".jsonl", ".xlsx", ".xls",
    ".parquet", ".txt", ".tsv", ".xml", ".npz", ".npy"
}
SKIP_DIRS = {
    ".git", "venv", ".venv", "__pycache__",
    ".conda", "node_modules"
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def dataset_name(path):
    rel = path.relative_to(ROOT)
    return rel.parts[0] if len(rel.parts) > 1 else "[project root]"

videos = []
metadata = []
errors = []
all_files = 0

for current, dirs, files in os.walk(ROOT):
    dirs[:] = [
        d for d in dirs
        if d not in SKIP_DIRS and not d.startswith(".")
    ]

    for filename in files:
        if filename.startswith("."):
            continue

        path = Path(current) / filename
        all_files += 1
        ext = path.suffix.lower()

        try:
            size = path.stat().st_size
        except OSError as e:
            errors.append([str(path), str(e)])
            continue

        if ext in VIDEO_EXT:
            videos.append((path, size))
        elif ext in META_EXT:
            metadata.append(path)

print(f"Discovered {len(videos)} videos. Hashing...")

hash_groups = defaultdict(list)
video_rows = []
hash_errors = []

for i, (path, size) in enumerate(videos, 1):
    try:
        digest = sha256(path)
        hash_groups[digest].append(path)

        video_rows.append({
            "path": str(path.relative_to(ROOT)),
            "dataset": dataset_name(path),
            "extension": path.suffix.lower(),
            "size_bytes": size,
            "sha256": digest,
            "hash_status": "ok",
        })
    except Exception as e:
        hash_errors.append([str(path), str(e)])

    if i % 500 == 0:
        print(f"Hashed {i}/{len(videos)}")

# Video-level report
with (OUT / "video_file_hashes.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=[
        "path", "dataset", "extension",
        "size_bytes", "sha256", "hash_status"
    ])
    writer.writeheader()
    writer.writerows(video_rows)

# Exact duplicate groups
duplicate_rows = []
for digest, paths in hash_groups.items():
    if len(paths) <= 1:
        continue

    for path in paths:
        duplicate_rows.append({
            "sha256": digest,
            "group_size": len(paths),
            "path": str(path.relative_to(ROOT)),
            "dataset": dataset_name(path),
        })

with (OUT / "exact_duplicate_groups.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=[
        "sha256", "group_size", "path", "dataset"
    ])
    writer.writeheader()
    writer.writerows(duplicate_rows)

# Per-dataset inventory
stats = defaultdict(Counter)

for path, size in videos:
    name = dataset_name(path)
    stats[name]["video_files"] += 1
    stats[name]["video_bytes"] += size

for path in metadata:
    stats[dataset_name(path)]["metadata_files"] += 1

for row in video_rows:
    stats[row["dataset"]]["hashed_videos"] += 1

for name, count in hash_groups.items():
    if len(count) > 1:
        for path in count:
            stats[dataset_name(path)]["duplicate_video_files"] += 1

with (OUT / "project_inventory.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    fields = [
        "dataset", "video_files", "hashed_videos",
        "metadata_files", "duplicate_video_files",
        "video_bytes"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for name in sorted(stats):
        writer.writerow({
            "dataset": name,
            **{key: stats[name][key] for key in fields[1:]}
        })

# Errors
with (OUT / "audit_errors.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)
    writer.writerow(["path", "error"])
    writer.writerows(errors + hash_errors)

duplicate_groups = sum(
    1 for paths in hash_groups.values() if len(paths) > 1
)
duplicate_files = sum(
    len(paths) - 1
    for paths in hash_groups.values() if len(paths) > 1
)

print("\n===== AUDIT SUMMARY =====")
print("Total regular files scanned:", all_files)
print("Video files discovered:", len(videos))
print("Videos hashed successfully:", len(video_rows))
print("Hash failures:", len(hash_errors))
print("Unique SHA-256 contents:", len(hash_groups))
print("Exact duplicate groups:", duplicate_groups)
print("Redundant duplicate files:", duplicate_files)
print("Metadata files:", len(metadata))
print("Other filesystem errors:", len(errors))
print("Reports saved to:", OUT)
