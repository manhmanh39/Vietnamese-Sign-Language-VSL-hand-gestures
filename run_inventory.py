import hashlib
import os
from pathlib import Path
import json

def is_video(p: Path):
    return p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

def is_metadata(p: Path):
    return p.suffix.lower() in {'.csv', '.json', '.jsonl', '.xlsx', '.parquet', '.txt', '.tsv'}

root = Path('.').resolve()
video_files = []
metadata_files = []
for p in root.rglob('*'):
    if p.is_file():
        if is_video(p):
            video_files.append(p)
        elif is_metadata(p):
            metadata_files.append(p)

total_videos = len(video_files)
# Count samples with usable metadata: assume metadata files contain any of these extensions (just count files)
metadata_samples = len(metadata_files)
# Compute SHA256 for each video and detect duplicates
hashes = {}
duplicate_count = 0
for vf in video_files:
    try:
        h = hashlib.sha256()
        with vf.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                h.update(chunk)
        digest = h.hexdigest()
        if digest in hashes:
            duplicate_count += 1
        else:
            hashes[digest] = vf
    except Exception as e:
        # skip unreadable files
        continue
unique_videos = len(hashes)

report = {
    'total_files': len(list(root.rglob('*'))),
    'total_video_files': total_videos,
    'total_metadata_files': metadata_samples,
    'unique_video_files_by_hash': unique_videos,
    'duplicate_video_files': duplicate_count,
}
print(json.dumps(report, indent=2, ensure_ascii=False))
