#!/usr/bin/env python3
"""Summarize confusions, duration effects, confidence, and weak classes."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def _label_columns(row):
    true_label = row.get("y_true", row.get("class_id"))
    predicted_label = row.get("y_pred", row.get("prediction"))
    return int(true_label), int(predicted_label)


def _frame_count(row):
    if row.get("frame_count"):
        try:
            return int(row["frame_count"])
        except ValueError:
            pass
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Frame-count analysis requires opencv-python.") from exc
    video_path = row.get("video_path")
    if not video_path:
        return None
    source = Path(video_path)
    if not source.is_absolute():
        source = ROOT / source
    if not source.is_file():
        return None
    capture = cv2.VideoCapture(str(source))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    return count or None


def frame_count_breakdown(rows):
    buckets = {"<16 frames": [], "16–32 frames": [], ">32 frames": []}
    unavailable = 0
    for row in rows:
        count = _frame_count(row)
        if count is None:
            unavailable += 1
            continue
        if count < 16:
            key = "<16 frames"
        elif count <= 32:
            key = "16–32 frames"
        else:
            key = ">32 frames"
        buckets[key].append(row)
    summary = []
    for bucket, samples in buckets.items():
        errors = sum(_label_columns(row)[0] != _label_columns(row)[1] for row in samples)
        summary.append({
            "bucket": bucket,
            "samples": len(samples),
            "errors": errors,
            "error_rate": errors / len(samples) if samples else None,
        })
    return summary, unavailable


def confidence_breakdown(rows):
    buckets = {"<0.3": [], "0.3–0.6": [], ">0.6": []}
    for row in rows:
        confidence = float(row["confidence"])
        if confidence < 0.3:
            key = "<0.3"
        elif confidence <= 0.6:
            key = "0.3–0.6"
        else:
            key = ">0.6"
        buckets[key].append(row)
    summary = []
    for bucket, samples in buckets.items():
        errors = sum(_label_columns(row)[0] != _label_columns(row)[1] for row in samples)
        summary.append({
            "bucket": bucket,
            "samples": len(samples),
            "errors": errors,
            "error_rate": errors / len(samples) if samples else None,
        })
    return summary


def export_review_frames(errors, output_dir, frames_per_clip):
    """Export evenly spaced PNGs for selected confusion pairs."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Frame export requires opencv-python; install requirements.txt first.") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    exported, unavailable = 0, 0
    for row in errors:
        source = Path(row["video_path"])
        if not source.is_absolute():
            source = ROOT / source
        if not source.is_file():
            unavailable += 1
            continue
        true_label, predicted_label = _label_columns(row)
        clip_dir = output_dir / f"true_{true_label}_pred_{predicted_label}" / str(row["sample_id"]).replace(":", "_")
        clip_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(source))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        positions = [round(index * (total - 1) / max(frames_per_clip - 1, 1)) for index in range(min(total, frames_per_clip))]
        for index, position in enumerate(positions):
            cap.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = cap.read()
            if ok:
                cv2.imwrite(str(clip_dir / f"frame_{index:02d}.png"), frame)
                exported += 1
        cap.release()
    return exported, unavailable


def duration_breakdown(rows):
    """Compare errors by clip-duration quartile when FPS metadata is available."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Duration analysis requires opencv-python.") from exc
    measured = []
    for row in rows:
        source = Path(row["video_path"])
        if not source.is_absolute():
            source = ROOT / source
        if not source.is_file():
            continue
        capture = cv2.VideoCapture(str(source))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        if fps > 0 and frames > 0:
            measured.append((frames / fps, row))
    if len(measured) < 4:
        return [], len(rows) - len(measured)
    measured.sort(key=lambda item: item[0])
    boundaries = [measured[(len(measured) * index) // 4][0] for index in range(1, 4)]
    buckets = [[] for _ in range(4)]
    for duration, row in measured:
        buckets[sum(duration > boundary for boundary in boundaries)].append((duration, row))
    summary = []
    for index, bucket in enumerate(buckets, start=1):
        errors = sum(_label_columns(row)[0] != _label_columns(row)[1] for _, row in bucket)
        summary.append((
            index,
            min(duration for duration, _ in bucket),
            max(duration for duration, _ in bucket),
            len(bucket),
            errors / len(bucket),
        ))
    return summary, len(rows) - len(measured)


def low_f1_classes(path, top):
    if path is None or not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return sorted(rows, key=lambda row: (float(row["f1"]), -int(row["support"])))[:top]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--per-class", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/error_summary.md"))
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--export-frames", action="store_true")
    parser.add_argument("--frames-per-clip", type=int, default=5)
    parser.add_argument("--analyze-duration", action="store_true")
    args = parser.parse_args()
    if args.top < 1 or args.frames_per_clip < 1:
        parser.error("--top and --frames-per-clip must be positive.")
    with args.predictions.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"confidence"}
    if not rows or not required.issubset(rows[0]) or not (
        {"y_true", "y_pred"}.issubset(rows[0])
        or {"class_id", "prediction"}.issubset(rows[0])
    ):
        raise ValueError("Prediction CSV must contain labels and confidence.")

    wrong = [row for row in rows if _label_columns(row)[0] != _label_columns(row)[1]]
    pairs = Counter(_label_columns(row) for row in wrong)
    top_pairs = pairs.most_common(args.top)
    confidences = [float(row["confidence"]) for row in wrong]
    lines = [
        "# Error analysis", "",
        f"- Samples: {len(rows)}",
        f"- Errors: {len(wrong)}",
        f"- Error confidence median: {median(confidences) if confidences else 0:.4f}",
        "", "## Most frequent confusions", "",
        "| True class | Predicted class | Count |",
        "| ---: | ---: | ---: |",
    ]
    lines += [f"| {actual} | {predicted} | {count} |" for (actual, predicted), count in top_pairs]

    frame_rows, unavailable = frame_count_breakdown(rows)
    lines += [
        "", "## Error rate by clip length", "",
        "| Clip length | Samples | Errors | Error rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {item['bucket']} | {item['samples']} | {item['errors']} | "
        f"{item['error_rate']:.2%} |" if item["error_rate"] is not None
        else f"| {item['bucket']} | 0 | 0 | n/a |"
        for item in frame_rows
    ]
    if unavailable:
        lines += ["", f"Frame count unavailable for {unavailable} clip(s)."]

    lines += [
        "", "## Error rate by confidence", "",
        "| Confidence | Samples | Errors | Error rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {item['bucket']} | {item['samples']} | {item['errors']} | "
        f"{item['error_rate']:.2%} |" if item["error_rate"] is not None
        else f"| {item['bucket']} | 0 | 0 | n/a |"
        for item in confidence_breakdown(rows)
    ]

    per_class_path = args.per_class
    if per_class_path is None:
        modality = args.predictions.stem.removeprefix("predictions_")
        per_class_path = args.predictions.parent / f"per_class_{modality}.csv"
    weak_classes = low_f1_classes(per_class_path, 10)
    lines += [
        "", "## Lowest per-class F1", "",
        "| Class | F1 | Support |",
        "| ---: | ---: | ---: |",
    ]
    if weak_classes:
        lines += [
            f"| {row['class_id']} | {float(row['f1']):.4f} | {row['support']} |"
            for row in weak_classes
        ]
    else:
        lines.append("| unavailable | n/a | n/a |")

    if args.analyze_duration:
        duration_rows, unavailable_duration = duration_breakdown(rows)
        lines += [
            "", "## Error rate by clip duration", "",
            "| Duration quartile | Range (s) | Samples | Error rate |",
            "| --- | ---: | ---: | ---: |",
        ]
        lines += [
            f"| Q{index} | {low:.2f}–{high:.2f} | {count} | {error_rate:.2%} |"
            for index, low, high, count, error_rate in duration_rows
        ]
        if unavailable_duration:
            lines += ["", f"Duration unavailable for {unavailable_duration} source clip(s)."]

    lines += [
        "", "## Review clips", "",
        "The source paths are retained in the prediction CSV; source videos are not copied into this repository.",
    ]
    if args.export_frames:
        selected_pairs = {pair for pair, _ in top_pairs}
        selected_by_pair = defaultdict(list)
        for row in wrong:
            pair = _label_columns(row)
            if pair in selected_pairs and len(selected_by_pair[pair]) < 3:
                selected_by_pair[pair].append(row)
        selected = [row for group in selected_by_pair.values() for row in group]
        frame_dir = args.output.parent / "errors" / args.predictions.stem
        exported, unavailable_clips = export_review_frames(selected, frame_dir, args.frames_per_clip)
        lines += [
            "",
            f"Exported {exported} review frame(s) to `{frame_dir}`; "
            f"{unavailable_clips} clip(s) were unavailable locally.",
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
