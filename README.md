# Vietnamese Sign Language (VSL) inference demo

This repository packages an inference-only research demo for 420 isolated Vietnamese signs. It provides three browser demos from one local Flask server:

- **Video to text:** upload an isolated-sign clip for a gloss prediction, confidence, Top-5, and heuristic Vietnamese rendering.
- **Text to sign:** map Vietnamese input to locally available glosses, apply a small auditable set of conservative ordering rules, then concatenate dataset clips or animate a 2D keypoint avatar.
- **Webcam:** capture browser frames and run the local recognizer; an optional segmented mode lets users record one sign at a time and choose from the model's Top-5 candidates.

This is research software, not a translation or interpretation service. Continuous-sign decoding is a sliding-window heuristic and has not been evaluated as CSLR.

## Repository layout

- `backend_app.py`: primary Flask application entry point.
- `src/`: reusable model, dataset, runtime, linguistic, and preprocessing modules.
- `scripts/`: command-line tools grouped by audit, data, evaluation, experiments, inference, serving, and training.
- `tests/`: automated tests and fixtures.
- `docs/reports/` and `docs/plans/`: research reports and project plans.
- `assets/`: labels, linguistic resources, and small metadata manifests.
- `data/`, `VSL_Dataset/`, and checkpoint folders: local or large research assets; do not commit generated media or pose caches.

## Fresh install

```bash
git clone --branch clean-final --single-branch https://github.com/manhmanh39/Vietnamese-Sign-Language-VSL-hand-gestures.git
cd Vietnamese-Sign-Language-VSL-hand-gestures
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`git lfs pull` downloads the release checkpoints tracked by Git LFS. CPU execution is supported but substantially slower; a compatible CUDA PyTorch installation is recommended for webcam use. Install `ffmpeg` for Text-to-Sign output (for example, `sudo apt-get install ffmpeg`).

## Included inference assets

The following checkpoints are versioned through Git LFS, not normal Git blobs:

| Asset | Size | Purpose |
| --- | ---: | --- |
| `checkpoints_combined_resnet50/sign_model_best.pt` | 110 MiB | RGB ResNet-50 + BiGRU recognizer |
| `checkpoints_fusion/fusion_viesign10k_best.pt` | 116 MiB | optional RGB/pose fusion model |
| `checkpoints_skeleton/stgcn_dg_handfix_spatial_seed42_best.pt` | 2.5 MiB | corrected ST-GCN, included in the default ensemble |
| `research_checkpoints/pose_temporal_uniform_v4_handfix/pose_temporal_uniform_v4_seed{42,123}_best.pt` | 7.0 MiB each | corrected default two-model pose TCN ensemble |
| `checkpoints_skeleton/stgcn_dg_best_spatial_seed42_best.pt` | 2.5 MiB | legacy fallback |
| `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed{42,123}_best.pt` | 7.0 MiB each | legacy fallback |
| `assets/linguistics/{lexicon,grammar_rules}.json` | 872 KiB combined | Vietnamese grammar rendering |
| `assets/labels/class_to_idx.json` | 12 KiB | class-label reference |
| `research_reports/webcam_confidence_calibration.json` | about 1.2 KiB | validation-fitted webcam confidence calibration |
| `research_reports/webcam_handfix_validation.json` | about 7.5 KiB | full 893-clip recorded-video HTTP replay summary |

No videos, pose caches, raw datasets, or intermediate training outputs are included. Research reports and metadata-only audit summaries are included; the 67 MiB TriViS motion index is excluded because its entries depend on excluded source media.

## Optional data for Text-to-Sign clips and avatar motion

Video-to-Text and Webcam work immediately after the fresh install. `data/processed/text_to_sign_manifest.csv` provides the Text-to-Sign gloss index, but the referenced source videos are not included in Git. Its 3,463 unique glosses comprise 420 primary VieSign-10K glosses and 3,043 additional SignConnect glosses. The backend prefers this manifest when present and falls back to `data/processed/islr_manifest.csv` if it is absent. Glosses without local keypoints fall back to their source video when available.

To extract MediaPipe Holistic keypoints for the local SignConnect Text-to-Sign videos, run:

```bash
python src/scripts/extract_skeleton_text_to_sign.py --workers 4
```

The resumable extractor writes NPZ files under `data/processed/text_to_sign_skeletons/` and a separate `text_to_sign_skeleton_manifest.csv`. These generated artifacts are local-only and must not be committed. Entries with unusable landmarks continue to render from video when a source clip exists.

Dataset audit for local Text-to-Sign media:

| Dataset | Glosses | Clips | Local video path | License / use |
| --- | ---: | ---: | --- | --- |
| VieSign-10K | 420 in the Task 1 manifest | 4,775 manifest rows | `VSL_Dataset/VieSign-10K/VieSign10K/video_raw/{sample_id}.mp4` | License is not stated in local metadata; follow the source [Zenodo terms](https://zenodo.org/records/17943573). |
| SignConnect | 3,314 | 4,362; all local files validated | `VSL_Dataset/SignConnect/Videos/{VIDEO}` | MIT in the local dataset README. Only glosses absent from VieSign are added. |
| QIPEDC | 3,314 | 4,362 manifest rows reference existing clips | `VSL_Dataset/videos/QIPEDC/{source_sample_id}.mp4`; `QIPEDC_Dataset/` itself contains metadata and audit images, not video | `license_status=not_checked` and labels are `unverified`; excluded pending rights and label review. |
| TUDIEN | 5,194 among rows with local media | 7,741 manifest rows reference existing files (7,810 source rows) | `VSL_Dataset/videos/TUDIEN/{video_id}.mp4` | `license_status=not_checked`; excluded pending rights and label review. |

The expanded CSV uses NFC/lowercase gloss keys, retains the first valid clip per gloss, and records the source/license. Do not copy dataset videos into Git. `scripts/data/build_signconnect_adapter.py` is for the overlapping recognition-training subset, not this Text-to-Sign inventory. `scripts/data/crawl_qipedc_api.py` and `scripts/data/crawl_qipedc_dictionary.py` collect QIPEDC metadata; `scripts/data/download_all_vsl_media.py` fetches media described by `VSL_Dataset/master_manifest_normalized.csv`. QIPEDC and TUDIEN remain excluded from the expanded manifest until rights and label accuracy are reviewed.

After confirming the [VieSign-10K Zenodo terms](https://zenodo.org/records/17943573), download it with the included helper, then build the local indexes:

```bash
python utils/download_viesign10k.py
python src/datasets/prepare_pools.py
python src/scripts/extract_skeleton_viesign10k_mediapipe.py
```

The helper downloads the official approximately 5.9 GB archive. Do not commit the downloaded dataset or generated `data/` directory.

## Run all three demos

Start the server:

```bash
python backend_app.py --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and use the **Video to Text**, **Text to Sign**, and **Webcam / Video Replay** tabs. Text-to-Sign first matches longest phrases from the local gloss inventory, then applies conservative, reported Vietnamese-to-gloss heuristics for thanking, frequency adverbs, negation, wh-questions, and time-topic order. The result panel shows the produced gloss sequence, applied rules, and unsupported words. These rules are not a complete or linguistically validated VSL grammar; a rule is applied only when its required gloss assets are available. Text-to-Sign defaults to a stylized 2D avatar animated from existing pose sequences; it is not a generative signing model. The webcam panel accepts a local MP4/WebM replay file. For more controlled webcam phrases, start a separate recording for each sign, finish it, and select a Top-5 candidate to append to the gloss sequence; this is manual segmentation, not continuous sentence recognition. For command-line checks in a second terminal:

Video-to-Text and Webcam default to the corrected RGB/ST-GCN/Pose-TCN probability ensemble. A preprocessing audit found that detected MediaPipe hand coordinates had zero visibility values in the saved skeletons; both skeleton normalizers therefore masked the hand coordinates. The corrected pipeline marks detected hands visible and interpolates gaps of at most two frames only when bounded by detections. The ST-GCN and two Pose-TCN checkpoints were retrained with this same preprocessing.

On the 893-clip validation split, the corrected offline ensemble reached 57.33% top-1 and 76.15% top-5 using validation-tuned weights (RGB/ST-GCN/Pose-TCN: 0.5/0.1/0.4). Against the previous ensemble, the paired top-1 difference was +7.17 percentage points (95% paired-bootstrap CI: +4.03 to +10.30 points; exact McNemar p=5.1e-6). These are validation results, not test-set results. A separate recorded-video replay through the webcam HTTP endpoint scored 49.16% top-1 and 71.33% top-5; five of 893 clips abstained because no hands were detected. This lower, more deployment-like result uses JPEG frames and server-side MediaPipe extraction, so the offline cached-skeleton score is not a webcam guarantee. The webcam requests 640×480 at 20 fps when supported and has optional horizontal mirroring; pose frames are downsampled to about 5 fps to match training extraction, while one-sign recording avoids idle frames and samples up to 64 RGB frames from recordings of up to about 12 seconds. MediaPipe complexity remains 2 to match training extraction. Text-to-Sign remains retrieval from existing glosses; the approximate “yêu” → “thương yêu” alias and unsupported words are disclosed.

```bash
# 1. Video-to-Text (replace clip.mp4 with an isolated-sign clip)
curl --data-binary @clip.mp4 -H 'Content-Type: video/mp4' \
  http://127.0.0.1:8000/api/v1/recognize-clip

# 2. Text-to-Sign (requires the optional dataset setup above)
curl -X POST http://127.0.0.1:8000/api/v1/text-to-sign \
  -H 'Content-Type: application/json' \
  -d '{"text":"tự tin","mode":"video"}'

# 3. Webcam/replay: open the Webcam tab, grant camera permission, or choose a local MP4/WebM replay file.
```

Avatar mode is the default and needs the locally generated pose files. Send `"mode":"video"` to use real recorded clips instead. The service explicitly returns `no_match` when a requested term has no locally available gloss.

## Docker

```bash
docker build -t vsl-inference-demo .
docker run --rm --gpus all -p 8000:8000 vsl-inference-demo
```

Docker builds receive the LFS-resolved checkpoint files only when the repository was cloned with `git lfs pull` first.

## Experiments and reproducibility

The evaluation protocol and the existing held-out results are described in [RESULTS.md](docs/reports/RESULTS.md). Run evaluation only when the local source videos and pose cache are available; the evaluator deliberately stops if an asset is missing rather than scoring a zero-filled fallback.

### HTV sentence-level translation experiment

The local ViSL-News/HTV source videos can support an experimental sentence-level video-to-Vietnamese task. This is separate from the 420-class isolated-sign recognizer and is not connected to the webcam or the three demo tabs. The source videos and derived weights are not redistributed; obtain and use them only under the dataset/source-video terms. The metadata transcripts are partly ASR-derived, and this experiment groups by actual HTV `video_id` to keep source videos disjoint across splits.

With the dataset and HTV source files already present under `VSL_Dataset/ViSL-News/`, activate the project environment and run:

```bash
source .venv/bin/activate
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('google/mt5-small', revision='73fb5dbe4756edadc8fbe8c769b0a109493acf7a'))"
python scripts/prepare_htv_slt.py
python scripts/train_htv_video_to_text.py
```

The default bounded run uses up to 4,000 training clips, 256 validation clips, 256 test clips, and two epochs. It reuses the included RGB sign-recognition backbone and the locally cached `google/mt5-small` checkpoint; it does not download assets. The output manifest, trained weights, metrics, and test predictions are written under the ignored `results/htv_slt/` directory. To use every available training row, pass `--train-limit 0`; full-dataset training requires substantially more time and memory.

The local preparation retained 25,266 of 26,395 metadata rows after requiring a downloaded source video and timestamps within that video's duration; 310 rows lacked a usable source file, 815 exceeded the local video's duration, and four had no source mapping. A bounded continuation trained on 8,000 clips and evaluated on 512 source-disjoint test clips had word error rate **1.649** and exact sentence match **0/512**. The generated text repeated phrases, so this model was **not integrated into the demo or webcam**. This experiment is a negative result, not a Vietnamese Sign Language translation system.

To reproduce that continuation after the default run:

```bash
python scripts/train_htv_video_to_text.py \
  --train-limit 8000 --validation-limit 512 --test-limit 512 --epochs 2 \
  --resume-checkpoint results/htv_slt/htv_video_to_text.pt \
  --output-dir results/htv_slt_8k
```

Its checkpoint, metrics, and predictions are written under the ignored `results/htv_slt_8k/` directory. The source-disjoint split separates videos, not signers: all five signers occur across splits. Because the transcript labels are ASR-derived and need not exactly match the interpreter's signs, and the evaluated model remains poor, do not use this experiment for live sentence recognition.

```bash
python3 scripts/audit_evaluation_setup.py
python3 scripts/capture_environment.py
python3 -m scripts.training.train_skeleton_stgcn_dg --single-run --aug-mode spatial --seed 42 --epochs 50 --patience 10 --save-prefix handfix_spatial
python3 -m scripts.training.train_pose_temporal_uniform_v4 --seed 42 --epochs 50 --patience 10
python3 -m scripts.training.train_pose_temporal_uniform_v4 --seed 123 --epochs 50 --patience 10
python3 scripts/evaluate.py --split val --output-dir results/val --modality rgb --checkpoint checkpoints_combined_resnet50/sign_model_best.pt
python3 scripts/evaluate.py --split val --output-dir results/val --modality skeleton --checkpoint checkpoints_skeleton/stgcn_dg_handfix_spatial_seed42_best.pt
python3 scripts/evaluate.py --split val --output-dir results/val --modality pose_tcn --checkpoint research_checkpoints/pose_temporal_uniform_v4_handfix/pose_temporal_uniform_v4_seed42_best.pt
python3 scripts/evaluate.py --split test --output-dir results/test --modality rgb --checkpoint checkpoints_combined_resnet50/sign_model_best.pt
python3 scripts/evaluate.py --split test --output-dir results/test --modality skeleton --checkpoint checkpoints_skeleton/stgcn_dg_handfix_spatial_seed42_best.pt
python3 scripts/evaluate.py --split test --output-dir results/test --modality pose_tcn --checkpoint research_checkpoints/pose_temporal_uniform_v4_handfix/pose_temporal_uniform_v4_seed42_best.pt
python3 scripts/evaluate.py --split test --output-dir results/test --modality fusion --checkpoint checkpoints_fusion/fusion_viesign10k_best.pt
python3 scripts/tune_fusion.py --val-results-dir results/val --test-results-dir results/test --output results/fusion_weights.json
python3 scripts/audit.py
# With the backend running and validation videos available:
python3 -m scripts.evaluation.benchmark_webcam_models --url http://127.0.0.1:8000/api/v1 --models rgb pose spatial_dg tuned_fusion --output research_reports/webcam_handfix_validation.json --write-calibration
python3 scripts/paired_bootstrap.py
python3 scripts/summarize_ablation.py --results-dir results/test
python3 scripts/error_analysis.py --predictions results/test/predictions_pose_tcn.csv --output results/test/error_summary_pose_tcn.md
python3 scripts/gradcam_rgb.py --video path/to/isolated_sign.mp4
```

The evaluator saves per-class metrics, confusion matrices, per-sample predictions, and compressed per-class probability arrays. Keep validation and test output directories separate: fusion weights are selected only from validation probabilities, then applied once to test probabilities. Metrics include a seeded 95% bootstrap interval for top-1 accuracy and the runtime environment. `--device cpu` and `--device cuda` provide comparable latency measurements on each available target; do not compare latency between different devices as though it were a model-only ablation. Signer separation is verified only where signer IDs exist: the retained VieSign-10K rows are disjoint, but SignConnect, QIPEDC, and TUDIEN lack signer IDs, so the pooled split is not certified fully cross-signer.

The paired comparison reports a bootstrap interval for the top-1 difference and an exact McNemar test. The RGB Grad-CAM command writes a qualitative frame-grid image to `results/gradcam_rgb.png`; it is not a causal explanation.

## Limitations

- Recognition is limited to the checkpoint's 420 isolated-sign classes.
- Text-to-Sign uses recorded video or pose sequences for supported glosses; its 2D avatar is not a generative avatar or sentence-level signing model.
- Webcam and replay behavior have not been benchmarked on every browser/camera combination; a camera may negotiate below the requested 640×480 resolution.
- The continuous webcam view is a 32-frame sliding window (about 1.6 seconds at the requested 20 fps, but browser/camera timing may vary) and can contain idle frames; pose frames are subsampled according to the negotiated camera rate to approximate the training extraction cadence. Manual one-sign capture is available but continuous sign segmentation is not implemented. Pose-based paths abstain with `no_match` when no hand landmarks are detected, and multiple signers in a frame are not explicitly separated.
- Mirroring is opt-in because the source video orientation is not guaranteed. The current webcam request has been validated with recorded-video replay, not a physical camera in this environment.
- Short hand-detection gaps are interpolated only when bounded by detections; longer occlusions and pose-joint confidence edge cases remain limitations.
- No credentials, datasets, local environments, caches, or generated demo videos are part of this release.
