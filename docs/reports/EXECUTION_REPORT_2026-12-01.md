# VSL Execution Report - 2026-12-01

## Status

The unified application is implemented and running locally on `http://127.0.0.1:8000`.

The strongest existing frozen isolated-sign recognizer is the **RGB + 3-seed Pose Temporal CNN ensemble**. The RGB Temporal Transformer pilot is weaker than the incumbent on validation and is not a finalist.

## Frozen Finalist

- Architecture: RGB ResNet50 stream + 3-seed dilated residual Pose Temporal CNN ensemble
- RGB weight: 0.75
- Pose TCN weight: 0.25
- RGB checkpoint: `checkpoints_combined_resnet50/sign_model_best.pt`
- Pose checkpoints:
  - `checkpoints_temporal_transformer/tcn/pose_temporal_tcn_seed42_best.pt`
  - `checkpoints_temporal_transformer/tcn/pose_temporal_tcn_seed123_best.pt`
  - `checkpoints_temporal_transformer/tcn/pose_temporal_tcn_seed2024_best.pt`
- Data: VieSign-10K, 420 classes, 4775 clips
- Fixed split: train 2962, validation 893, test 920
- Selection: 0.5 validation Top-1 + 0.5 validation Macro-F1. Test was not used for selection.

## Untouched Test Metrics

| Metric | Ensemble |
|---|---:|
| Top-1 | 30.1087% |
| Top-3 | 40.5435% |
| Top-5 | 46.4130% |
| Macro-F1 | 28.5444% |
| Forward/inference ms per sample | 0.147 |

Validation ensemble: Top-1 50.1680%, Top-3 65.0616%, Top-5 69.7648%, Macro-F1 45.5301%. The best RGB Temporal Transformer pilot reached 39.6417% Top-1 and 36.1792% Macro-F1 on validation, so it was discarded.

## Serious Candidate Comparison

| Candidate | Validation Top-1 | Validation Macro-F1 | Test Top-1 | Status |
|---|---:|---:|---:|---|
| RGB + 3-seed Pose TCN ensemble | 50.168% | 45.530% | 30.109% | Frozen finalist |
| RGB + ST-GCN ensemble | 46.921% | 42.174% | 29.457% | Not selected |
| Pose Temporal CNN ensemble | 47.592% | 43.362% | 27.391% pilot | Weaker |
| RGB Temporal Transformer | 39.642% | 36.179% | Not evaluated | Discarded |
| RGB ST-GCN-v2 skeleton-only | 23.044% test | 20.595% test | 23.044% | Narrow pose candidate |

Test metrics were not repeatedly used for model selection.

## Dataset Audit

| Dataset | Video | Image | Skeleton/keypoints | Provenance/use |
|---|---:|---:|---:|---|
| VieSign-10K | 10,553 | 0 | 0 | Isolated RGB recognition; primary frozen benchmark |
| SignConnect | 4,362 | 0 | 0 | MIT; 3,315 labels; 271 labels overlap VieSign; adapter built |
| Multi-VSL-front-skeleton | 0 | 0 | 87,179 | 28,406 NPZ clips, 30 signers; raw class mapping not safely merged with VieSign |
| TriViS-MediaPipe | 0 | 0 | 169 | Parquet keypoints; label/sign alignment not established |
| VOYA_VSL | 0 | 0 | 161 | Skeleton/NPZ; license MIT in README |
| VSL-25K | 0 | 26,000 | 0 | Isolated images; label compatibility requires adapter |
| VSL-v2 | 0 | 58,439 | 0 | Isolated images; label compatibility requires adapter |
| ViSL-News | 20,590 | 0 | 0 | Continuous/news video candidates; alignment and licenses remain unresolved |
| ViSignLanguage-Video | 0 | 12 | 0 | Small video source; insufficient inventory evidence |
| Parallel-Corpus-Vie-VSL | 0 | 0 | 0 | Parallel Vietnamese/VSL text files and XLSX/RAR; no synchronized sign clip pairs or avatar assets |
| VSL-HamNoSys | 0 | 0 | 0 | HamNoSys notation and text data; license file exists |

SignConnect adapter: `VSL_Dataset/adapters/signconnect_viesign_overlap/signconnect_overlap_manifest.csv`

- 273 deduplicated compatible recordings
- 199 train, 31 validation, 43 explicitly held out
- Recording variants ending B/N/T are deduplicated by stem
- No SignConnect recording is mixed into the VieSign untouched test

## Product Workflows

### A. Video to Text

- Isolated upload endpoint: `/api/v1/recognize-clip`
- Real request tested: 241.08 ms end-to-end for a real VieSign MP4 with the RGB stream.
- The response reports gloss, confidence, Top-3/Top-5, and uncertainty threshold.
- Continuous decoding code exists, but signed continuous clips with aligned gloss sequences are not available in sufficient verified form. It is not claimed as sentence recognition.

### B. Real-time Webcam

- Endpoint: `/api/v1/webcam/predict-frames`
- Browser pipeline uses 16-frame batches and stable RGB model inference.
- Malformed Base64 now returns HTTP 400 instead of 500.
- `/api/v1/health` reports no local `/dev/video0` device in this environment.
- Actual browser-camera latency was not measured on a host device; 241 ms uploaded-video latency is not a substitute.

### C. Text to Avatar/Video

- Endpoint: `/api/v1/text-to-sign`
- Exact supported gloss lookup is implemented for the 420 VieSign vocabulary.
- The known gloss `tự tin` generated a real MP4 at `frontend/static/t2v_avatar_c60509994a.mp4`.
- Generated duration: 1.5 seconds, size: 121 KB.
- Unsupported text is returned explicitly and no placeholder or repeated clip is fabricated.
- The parallel text corpus has no synchronized video/skeleton translation pairs, so no Vietnamese-to-gloss sequence model or genuine avatar motion synthesis is supported.

## Launch

```bash
cd /home/embiekhochiu/manh_code/VSL
/usr/bin/python3 backend_app.py
```

Open `http://127.0.0.1:8000`.

Health: `curl http://127.0.0.1:8000/api/v1/health`

## Reproducible Scripts

- Dataset audit: `python3 -m scripts.data.build_dataset_audit`
- SignConnect adapter: `python3 -m scripts.data.build_signconnect_adapter`
- RGB Temporal Transformer: `python3 -m scripts.training.train_rgb_temporal_transformer --seed 42 --epochs 60 --patience 12 --batch-size 64`
- Frozen TCN ensemble test: `python3 -m scripts.evaluation.evaluate_pose_tcn_ensemble`
- Unified application: `python3 backend_app.py`

## Candid Assessment

- Genuinely functional: 420-class isolated RGB recognition, confidence/Top-k response, upload validation, exact-gloss avatar rendering, health and labels APIs, controlled unsupported-text responses.
- Supported but limited: pose ensemble/fusion and signer-independent experimental models; test accuracy remains low and must not be presented as production-grade.
- Unsupported: continuous VSL-to-Vietnamese sentence translation, genuine text-to-sign motion synthesis, synchronized Vietnamese/VSL sequence corpus, and deployed webcam hardware latency.
- Signer leakage and dataset leakage are not fully provable across all crawled sources. The frozen VieSign test split is kept separate, and SignConnect adapter records are deduplicated and held out explicitly.
