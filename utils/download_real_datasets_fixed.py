#!/usr/bin/env python3
"""
Robust downloader for public Vietnamese Sign Language (VSL) datasets.

Highlights
----------
- Hugging Face downloads use snapshot_download(max_workers=N): files are fetched
  concurrently and the Hub cache resumes/reuses completed files on reruns.
- Existing complete ViSignLanguage-Video and SignConnect folders are recognized
  using their known video counts.
- A completion marker is written only after a downloader returns successfully.
- Interrupted/partial Hugging Face downloads can be rerun safely.
- CSV report is updated after every dataset, so Ctrl+C does not lose prior rows.
- Restricted, invalid, or placeholder sources are listed as unavailable instead
  of pretending they downloaded successfully.
- Dataset downloads run one dataset at a time to avoid saturating bandwidth;
  files inside each Hugging Face dataset download in parallel.

Run from the project root or from any directory:
    python utils/download_real_datasets_fixed.py --workers 8

Stop safely with Ctrl+C. Rerun the same command to resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import zipfile
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple


# This file is expected to live in <project_root>/utils/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "VSL_Dataset"
REPORT_DEFAULT = DATA_ROOT / "download_report.csv"
MARKER_NAME = ".download_complete.json"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
DATA_EXTENSIONS = {
    *VIDEO_EXTENSIONS,
    ".npz", ".npy", ".png", ".jpg", ".jpeg", ".bmp", ".webp",
    ".json", ".jsonl", ".csv", ".tsv", ".txt", ".xlsx", ".xls",
    ".pkl", ".pickle", ".pt", ".pth", ".npy", ".parquet",
    ".wav", ".mp3", ".flac", ".siGML".lower(), ".xml", ".zip", ".rar",
}
IGNORED_DIRS = {".git", ".cache", "__pycache__"}
IGNORED_FILES = {MARKER_NAME, ".gitattributes"}


def log(message: str) -> None:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def human_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024 * 1024), 2)


def iter_data_files(folder: Path) -> Iterable[Path]:
    """Yield meaningful dataset files, excluding Git/HF caches and metadata."""
    if not folder.exists():
        return
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative_parts = path.relative_to(folder).parts
        except ValueError:
            continue
        if any(part in IGNORED_DIRS for part in relative_parts):
            continue
        if path.name in IGNORED_FILES or path.name.endswith(".incomplete"):
            continue
        if path.suffix.lower() in DATA_EXTENSIONS:
            yield path


def count_data_files(folder: Path) -> int:
    return sum(1 for _ in iter_data_files(folder))


def count_video_files(folder: Path) -> int:
    return sum(
        1 for path in iter_data_files(folder)
        if path.suffix.lower() in VIDEO_EXTENSIONS
    )


def folder_size_mb(folder: Path) -> float:
    if not folder.exists():
        return 0.0
    total = 0
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative_parts = path.relative_to(folder).parts
            if any(part in IGNORED_DIRS for part in relative_parts):
                continue
            total += path.stat().st_size
        except (OSError, ValueError):
            pass
    return human_mb(total)


def write_marker(folder: Path, source: str) -> None:
    marker = {
        "source": source,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_files": count_data_files(folder),
        "size_MB": folder_size_mb(folder),
    }
    (folder / MARKER_NAME).write_text(
        json.dumps(marker, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def has_valid_marker(folder: Path, source: str) -> bool:
    marker_path = folder / MARKER_NAME
    if not marker_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        return marker.get("source") == source
    except (OSError, json.JSONDecodeError):
        return False


def hf_download(repo_id: str, dest: Path, workers: int) -> None:
    """Download a HF dataset repository concurrently; reruns reuse/resume files."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu huggingface_hub. Cài bằng: pip install -U huggingface_hub"
        ) from exc

    dest.mkdir(parents=True, exist_ok=True)
    log(f"Hugging Face: {repo_id} | workers={workers} | đích={dest}")
    # max_workers controls parallel file downloads. The Hub cache and local-dir
    # metadata allow completed files to be reused and interrupted files resumed.
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest),
        max_workers=workers,
        force_download=False,
    )


def kaggle_download(dataset_slug: str, dest: Path) -> None:
    try:
        import kaggle
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu kaggle. Cài bằng: pip install -U kaggle"
        ) from exc

    dest.mkdir(parents=True, exist_ok=True)
    log(f"Kaggle: {dataset_slug} | đích={dest}")
    kaggle.api.dataset_download_files(
        dataset=dataset_slug,
        path=str(dest),
        unzip=True,
        force=False,
        quiet=False,
    )


def git_clone_or_update(repo_url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if (dest / ".git").is_dir():
        log(f"Git repository đã tồn tại, cập nhật: {dest}")
        subprocess.run(
            ["git", "-C", str(dest), "pull", "--ff-only", "--depth", "1"],
            check=True,
        )
        return

    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(
            f"{dest} đã tồn tại nhưng không phải Git repository. "
            "Không tự ghi đè để tránh làm mất dữ liệu."
        )

    if dest.exists():
        dest.rmdir()

    log(f"Git clone: {repo_url} → {dest}")
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(dest)],
        check=True,
    )


def curl_resume(url: str, dest: Path) -> None:
    """Resume a single direct-download URL into a .part file, then rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and dest.stat().st_size > 0:
        log(f"Đã có file, bỏ qua: {dest}")
        return

    log(f"curl resume: {url} → {part}")
    subprocess.run(
        [
            "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
            "-C", "-", "-o", str(part), url,
        ],
        check=True,
    )
    if not part.exists() or part.stat().st_size == 0:
        raise RuntimeError(f"Download không tạo được file hợp lệ: {part}")
    part.replace(dest)


def file_md5(path: Path) -> str:
    """Calculate MD5 incrementally without loading the whole file into RAM."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def zenodo_download(
    record_id: str,
    filename: str,
    expected_md5: str,
    expected_size: int,
    dest: Path,
    workers: int = 8,
) -> None:
    """Parallel, resumable HTTP Range download from Zenodo with MD5 verification."""
    import math
    import re
    import requests

    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / filename
    part = dest / (filename + ".part")
    chunk_dir = dest / (filename + ".chunks")

    api_url = f"https://zenodo.org/api/records/{record_id}"
    log(f"Đọc metadata Zenodo record {record_id}")

    response = requests.get(api_url, timeout=60)
    response.raise_for_status()
    record = response.json()

    remote_file = next(
        (item for item in record.get("files", []) if item.get("key") == filename),
        None,
    )
    if remote_file is None:
        raise RuntimeError(f"Không tìm thấy {filename} trong Zenodo record.")

    if int(remote_file.get("size", -1)) != expected_size:
        raise RuntimeError("Kích thước file trên Zenodo không khớp cấu hình.")

    if remote_file.get("checksum", "").lower() != f"md5:{expected_md5}".lower():
        raise RuntimeError("MD5 metadata trên Zenodo không khớp cấu hình.")

    links = remote_file.get("links", {})
    download_url = links.get("download") or links.get("self") or links.get("content")
    if not download_url:
        raise RuntimeError(f"Không tìm thấy URL tải. Links: {links}")

    # Reuse an existing verified archive.
    if archive.is_file():
        actual_md5 = file_md5(archive)
        if actual_md5.lower() != expected_md5.lower():
            raise RuntimeError(
                f"ZIP tồn tại nhưng MD5 sai: {actual_md5}. "
                "Không tự ghi đè file."
            )
        log("ZIP đã tồn tại và MD5 hợp lệ.")

    else:
        # Preserve a possible old single-stream partial file.
        if part.exists() and part.stat().st_size:
            legacy = dest / (filename + ".single-stream.part")
            if not legacy.exists():
                part.rename(legacy)
                log(f"Giữ file tải dở kiểu cũ tại: {legacy}")
            else:
                log(f"File tải dở cũ vẫn được giữ tại: {legacy}")

        chunk_dir.mkdir(parents=True, exist_ok=True)

        chunk_size = 128 * 1024 * 1024
        workers = max(1, min(int(workers), 20))
        total_chunks = math.ceil(expected_size / chunk_size)

        def download_chunk(index: int) -> None:
            start = index * chunk_size
            end = min(start + chunk_size, expected_size) - 1
            expected_length = end - start + 1
            chunk_path = chunk_dir / f"{index:05d}.part"

            if chunk_path.is_file() and chunk_path.stat().st_size == expected_length:
                return

            for attempt in range(1, 6):
                offset = chunk_path.stat().st_size if chunk_path.exists() else 0

                if offset > expected_length:
                    chunk_path.unlink()
                    offset = 0

                if offset == expected_length:
                    return

                range_start = start + offset
                headers = {"Range": f"bytes={range_start}-{end}"}

                try:
                    with requests.get(
                        download_url,
                        headers=headers,
                        stream=True,
                        timeout=(30, 180),
                    ) as r:
                        if r.status_code != 206:
                            raise RuntimeError(
                                f"Chunk {index}: cần HTTP 206, "
                                f"nhận HTTP {r.status_code}"
                            )

                        content_range = r.headers.get("Content-Range", "")
                        match = re.fullmatch(
                            r"bytes (\d+)-(\d+)/(\d+)", content_range
                        )
                        if not match:
                            raise RuntimeError(
                                f"Chunk {index}: Content-Range không hợp lệ: "
                                f"{content_range}"
                            )

                        actual_start, actual_end, actual_total = map(
                            int, match.groups()
                        )
                        if (
                            actual_start != range_start
                            or actual_end != end
                            or actual_total != expected_size
                        ):
                            raise RuntimeError(
                                f"Chunk {index}: server trả sai byte range: "
                                f"{content_range}"
                            )

                        mode = "ab" if offset else "wb"
                        with chunk_path.open(mode) as f:
                            for data in r.iter_content(chunk_size=4 * 1024 * 1024):
                                if data:
                                    f.write(data)

                    if chunk_path.stat().st_size != expected_length:
                        raise RuntimeError(
                            f"Chunk {index}: thiếu dữ liệu "
                            f"({chunk_path.stat().st_size}/{expected_length})."
                        )

                    return

                except Exception:
                    if attempt == 5:
                        raise
                    log(
                        f"Chunk {index + 1}/{total_chunks} lỗi lần "
                        f"{attempt}; sẽ thử lại."
                    )
                    time.sleep(min(attempt * 3, 15))

        log(
            f"Bắt đầu tải song song {expected_size / (1024**3):.2f} GB | "
            f"{total_chunks} chunks | {workers} workers"
        )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(download_chunk, range(total_chunks)))

        # Assemble chunks in order.
        log("Tải xong các chunks; đang ghép thành ZIP.")
        with part.open("wb") as output:
            for index in range(total_chunks):
                chunk_path = chunk_dir / f"{index:05d}.part"
                if not chunk_path.is_file():
                    raise RuntimeError(f"Thiếu chunk {index}.")
                with chunk_path.open("rb") as chunk:
                    shutil.copyfileobj(chunk, output, length=8 * 1024 * 1024)

        if part.stat().st_size != expected_size:
            raise RuntimeError(
                f"File ghép sai kích thước: {part.stat().st_size}/{expected_size}"
            )

        actual_md5 = file_md5(part)
        if actual_md5.lower() != expected_md5.lower():
            raise RuntimeError(
                f"MD5 không khớp: expected={expected_md5}, actual={actual_md5}. "
                "Giữ lại chunks để kiểm tra."
            )

        part.replace(archive)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        log("Ghép file và xác minh MD5 thành công.")

    # Safe ZIP extraction: reject path traversal.
    log(f"Giải nén {archive.name}")
    extracted_count = 0
    root = dest.resolve()

    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise RuntimeError(f"ZIP chứa đường dẫn không an toàn: {info.filename}")

            output_path = (dest / member).resolve()
            if output_path != root and root not in output_path.parents:
                raise RuntimeError(f"ZIP chứa đường dẫn ngoài thư mục đích: {info.filename}")

        for info in zf.infolist():
            if info.is_dir():
                continue
            zf.extract(info, dest)
            extracted_count += 1

    extracted_files = [
        p for p in iter_data_files(dest)
        if p.resolve() != archive.resolve()
    ]
    if not extracted_files:
        raise RuntimeError("Giải nén xong nhưng không tìm thấy file dữ liệu.")

    log(
        f"Giải nén hoàn tất: {len(extracted_files)} file dữ liệu. "
        "ZIP gốc được giữ lại."
    )


# Active sources. Dataset files within each HF repository download in parallel.
# Dataset-level execution remains sequential to avoid competing huge downloads.
DATASETS: List[Tuple[str, str, Callable[[Path, int], None]]] = [
    (
        "ViSignLanguage-Video",
        "hf:star092304/ViSignLanguage-Video",
        lambda dest, workers: hf_download(
            "star092304/ViSignLanguage-Video", dest, workers
        ),
    ),
    (
        "SignConnect",
        "hf:Lakeserl/SignConnect",
        lambda dest, workers: hf_download(
            "Lakeserl/SignConnect", dest, workers
        ),
    ),
    (
        "Multi-VSL-front-skeleton",
        "hf:Tri1/Multi-VSL-front-skeleton",
        lambda dest, workers: hf_download(
            "Tri1/Multi-VSL-front-skeleton", dest, workers
        ),
    ),
    (
        "VSL-25K",
        "kaggle:mcphngnga/dataset-vsl",
        lambda dest, workers: kaggle_download(
            "mcphngnga/dataset-vsl", dest
        ),
    ),
    (
        "VSL-v2",
        "kaggle:cuongnk9104/vsl-v2",
        lambda dest, workers: kaggle_download(
            "cuongnk9104/vsl-v2", dest
        ),
    ),
    (
        "Parallel-Corpus-Vie-VSL",
        "git:https://github.com/BichDiep/Parallel-Corpus-Vie-VSL.git",
        lambda dest, workers: git_clone_or_update(
            "https://github.com/BichDiep/Parallel-Corpus-Vie-VSL.git", dest
        ),
    ),
    (
        "VSL-HamNoSys",
        "git:https://github.com/raianrido/VSL.git",
        lambda dest, workers: git_clone_or_update(
            "https://github.com/raianrido/VSL.git", dest
        ),
    ),
    (
        "VOYA_VSL",
        "hf:Kateht/VOYA_VSL",
        lambda dest, workers: hf_download(
            "Kateht/VOYA_VSL", dest, workers
        ),
    ),
    (
        "VieSign-10K",
        "zenodo:23610105",
        lambda dest, workers: zenodo_download(
            record_id="23610105",
            filename="VieSign10K.zip",
            expected_md5="e8f5993a6003bec84663c073b777a1f3",
            expected_size=5882048864,
            dest=dest,
            workers=workers,
        ),
    ),
]


# These are deliberately not auto-downloaded. Their former entries were gated,
# access-controlled, unverified, or contained a placeholder URL/identifier.
UNAVAILABLE_SOURCES = [
    (
        "Multi-VSL (HF WACV 2025)",
        "requires_access",
        "Etdihatthoc/Multi-VSL_WACV_2025 trả về 401; cần được cấp quyền trên Hugging Face. "
        "Không đụng tới bản Multi-VSL người dùng đã tải ở thư mục datasets/Multi-VSL.",
    ),
    (
        "TriViS",
        "requires_access",
        "Nguồn TriViS đầy đủ là gated/restricted; cần xin quyền truy cập trước "
        "(không dùng repo phuocnguyen/tri-vis-dataset cũ).",
    ),
    (
        "VSL400",
        "restricted",
        "Dataset có điều kiện truy cập/thoả thuận dữ liệu; không dùng Kaggle slug "
        "vnnoname/vsl400 cũ vì nguồn đó không hợp lệ.",
    ),
    (
        "KVSL",
        "needs_real_url",
        "Google Drive ID trong script cũ là PLACEHOLDER; cần link/ID thật trước khi tải.",
    ),
]


def load_report(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    if not path.exists():
        return rows
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("dataset"):
                    rows[row["dataset"]] = row
    except (OSError, csv.Error):
        log(f"Không đọc được report cũ, sẽ tạo report mới: {path}")
    return rows


def save_report(path: Path, rows: Dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "status", "files", "video_files", "size_MB",
        "source", "updated_at", "error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in sorted(rows):
            writer.writerow({key: rows[name].get(key, "") for key in fields})


def report_row(
    name: str,
    status: str,
    target: Optional[Path],
    source: str,
    error: str = "",
) -> dict:
    exists = target is not None and target.exists()
    return {
        "dataset": name,
        "status": status,
        "files": count_data_files(target) if exists else 0,
        "video_files": count_video_files(target) if exists else 0,
        "size_MB": folder_size_mb(target) if exists else 0,
        "source": source,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resumable concurrent downloader for public VSL datasets."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Số file tải đồng thời cho mỗi Hugging Face dataset (mặc định: 8).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_DEFAULT,
        help="Đường dẫn CSV report.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--ignore-errors",
        dest="ignore_errors",
        action="store_true",
        help="Tiếp tục dataset tiếp theo nếu một dataset lỗi (mặc định).",
    )
    group.add_argument(
        "--stop-on-error",
        dest="ignore_errors",
        action="store_false",
        help="Dừng ngay khi một dataset lỗi.",
    )
    parser.set_defaults(ignore_errors=True)
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 32:
        parser.error("--workers phải nằm trong khoảng 1–32.")

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    report = load_report(args.report)

    log(f"Project root: {PROJECT_ROOT}")
    log(f"Dataset root: {DATA_ROOT}")
    log(f"Hugging Face workers: {args.workers}")
    log("Dataset được xử lý tuần tự; file trong từng HF dataset được tải song song.")

    # Existing datasets from the user's earlier successful downloads.
    # Use exact known video totals so partial folders are not accidentally skipped.
    known_complete_video_counts = {
        "ViSignLanguage-Video": 8364,
        "SignConnect": 4362,
    }

    for name, source, downloader in DATASETS:
        target = DATA_ROOT / name

        # A marker is only written after a successful complete downloader run.
        if has_valid_marker(target, source):
            log(f"SKIP {name}: có completion marker hợp lệ.")
            report[name] = report_row(name, "skipped_complete", target, source)
            save_report(args.report, report)
            continue

        # Recognize the two previously completed local video datasets.
        required_videos = known_complete_video_counts.get(name)
        if required_videos is not None and target.is_dir():
            actual_videos = count_video_files(target)
            if actual_videos >= required_videos:
                log(
                    f"SKIP {name}: đã có {actual_videos}/{required_videos} video."
                )
                write_marker(target, source)
                report[name] = report_row(name, "skipped_existing", target, source)
                save_report(args.report, report)
                continue

        existing_files = count_data_files(target) if target.exists() else 0
        if existing_files:
            log(
                f"RESUME {name}: đang có {existing_files} file dữ liệu; "
                "sẽ giữ file hiện có và tải phần còn thiếu."
            )
        else:
            log(f"START {name}")

        try:
            downloader(target, args.workers)
            files = count_data_files(target)
            if files == 0:
                raise RuntimeError(
                    "Downloader kết thúc nhưng không tìm thấy file dữ liệu; "
                    "không đánh dấu completed."
                )

            write_marker(target, source)
            report[name] = report_row(name, "completed", target, source)
            log(
                f"DONE {name}: {files} data files, "
                f"{folder_size_mb(target)} MB"
            )
            save_report(args.report, report)

        except KeyboardInterrupt:
            log(f"Đã nhận Ctrl+C khi tải {name}. File đã tải được giữ lại.")
            report[name] = report_row(
                name, "interrupted", target, source,
                "Interrupted by user; rerun the same command to resume.",
            )
            save_report(args.report, report)
            return 130

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log(f"FAILED {name}: {error}")
            report[name] = report_row(name, "failed", target, source, error)
            save_report(args.report, report)
            if not args.ignore_errors:
                log("Dừng do --stop-on-error.")
                return 1

    for name, status, reason in UNAVAILABLE_SOURCES:
        log(f"NOT DOWNLOADED {name}: {reason}")
        report[name] = report_row(
            name, status, None, "manual_access_or_source_required", reason
        )
        save_report(args.report, report)

    log(f"Report đã được cập nhật: {args.report}")
    log("Hoàn tất các lượt thử tải dataset.")
    return 0


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    sys.exit(main())
