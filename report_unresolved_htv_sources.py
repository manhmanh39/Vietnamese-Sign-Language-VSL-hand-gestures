#!/usr/bin/env python3
"""Export the ViSL-News source titles that still have no verified HTV URL."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path("VSL_Dataset/ViSL-News")
OUT = ROOT / "htv_unresolved_sources.csv"


def read(name: str) -> list[dict[str, str]]:
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    metadata = read("all_metadata.csv")
    verified = {row["source_candidate"] for row in read("htv_verified_source_manifest.csv")}
    candidates = read("htv_vi_title_candidates.csv")
    error_ids = {row["video_id"] for row in read("htv_vi_title_errors.csv")}

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in metadata:
        if row["source_candidate"] not in verified:
            grouped[row["source_candidate"]].append(row)

    candidates_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        if row["source_candidate"] in grouped:
            candidates_by_source[row["source_candidate"]].append(row)

    output = []
    for source, clips in sorted(grouped.items()):
        source_candidates = candidates_by_source[source]
        errors = sum(row["video_id"] in error_ids for row in source_candidates)
        if not source_candidates:
            status = "no_HTV_candidate_found"
        elif errors:
            status = "retry_direct_title_lookup"
        else:
            status = "manual_title_review"
        output.append({
            "source_candidate": source,
            "clip_count": len(clips),
            "clip_duration_sec": f"{sum(float(row['duration']) for row in clips):.3f}",
            "candidate_count": len(source_candidates),
            "failed_title_lookups": errors,
            "next_action": status,
            "file_ids": "|".join(row["file_id"] for row in clips),
        })

    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} unresolved sources to {OUT}")


if __name__ == "__main__":
    main()
