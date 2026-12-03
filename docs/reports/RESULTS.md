# Experimental protocol

Evaluation is held-out only: `data/processed/islr_manifest.csv` has 2,962 train, 893 validation, and 920 test rows. The non-null signer sets are disjoint (22 / 9 / 8 signers respectively). Checkpoint selection must use validation only; `scripts/evaluate.py --split test` is for final reporting.

## Current reproduced result

The evaluation CLI was run in `.venv` with Python 3.10.12, PyTorch 2.6.0+cu124, CUDA 12.4, and an NVIDIA RTX 3060. The final split contains 920 clips; confidence intervals use 1,000 seeded bootstrap resamples.

| Test modality | Top-1 (95% bootstrap CI) | Top-5 | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: | ---: |
| RGB | 13.15% (10.98–15.43%) | 20.65% | 0.1265 | 0.1121 |
| Skeleton ST-GCN | 29.13% (26.30–32.17%) | 47.50% | 0.2478 | 0.2552 |
| Pose TCN | 33.26% (30.54–36.41%) | 56.09% | 0.2845 | 0.3010 |
| Learned RGB/skeleton fusion checkpoint | 15.76% (13.37–18.04%) | 24.02% | 0.1506 | 0.1350 |
| Validation-tuned probability fusion | 36.96% (34.02–40.11%) | 57.61% | 0.3225 | 0.3376 |

The validation search selected `(RGB, skeleton, pose TCN) = (0.6, 0.2, 0.2)` from a 0.1-step simplex: validation top-1 49.94%, top-5 69.43%, macro-F1 0.4347. Test performance was then measured with these fixed weights. Although the independent top-1 confidence intervals overlap, the paired 5,000-resample bootstrap on the same 920 clips gives a difference of +3.70 percentage points (95% CI +1.63 to +5.76 points). Exact two-sided McNemar testing gives p=0.00077 (66 fusion-only correct vs 32 pose-only correct). The tuned fusion therefore improves over this pose-TCN baseline on this test split; this does not establish generalization beyond this dataset. The backend now defaults Video-to-Text and Webcam to this validation-tuned ensemble; live pose extraction may differ from the offline evaluation pipeline. The learned fusion checkpoint underperformed each standalone pose model and remains a negative result.

The webcam API was also evaluated on all 893 validation clips using the replay endpoint and JPEG-quality-90 frames. The tuned model returned predictions for 888 clips and `no_match` for 5; counting abstentions as incorrect, overall top-1 was 41.10%. Among clips with detected hands, top-1 was 41.33%, top-5 63.18%, and macro-F1 0.3841. Temperature 0.599818 and threshold 0.152332 were fit on validation only; the threshold produced 79.96% coverage and 48.04% selective top-1 accuracy. MediaPipe can report hand landmarks with visibility 0.0 even when detected, so the no-hand guard checks their raw coordinates while preserving the original confidence channel for checkpoint preprocessing parity. This is recorded-video replay, not a benchmark across physical cameras or browsers.

Baselines on the same test split: uniform random expected top-1 is 0.24% and top-5 1.19%; predicting the most frequent training class (class 340) gives 0.87% top-1. The preprocessing/provenance audit confirms exact RGB evaluation/webcam tensor parity and validation-only fusion provenance. No overlap is found among known VieSign-10K signers, but signer IDs are absent for SignConnect, QIPEDC, and TUDIEN; the pooled split therefore cannot be certified fully cross-signer. Scale invariance holds to numerical tolerance for landmarks with confidence >=0.3; low-confidence/missing joints are less stable due to normalization floors, and the checkpoint preprocessing has intentionally not been changed.

The pooled manifest contains 4,775 clips (2,962 train, 893 validation, 920 test) across VieSign-10K, SignConnect, QIPEDC, and TUDIEN. The train split is 62.0% of the manifest, not 30%; nevertheless, per-class train support is long-tailed (mean 7.05, median 7, range 1–23), with 155 of 420 classes having at most five training clips. A read-only rebuild of `src/datasets/prepare_pools.py` found 8,799 candidate rows with existing media; after path deduplication, its `min_samples=6` normalized-gloss threshold removes 4,024 rows belonging to 3,071 low-frequency glosses, leaving the 4,775-row/420-class manifest. Of those removed rows, 3,811 are SignConnect entries. This preparation step does not filter clips using MediaPipe or hand detection.

VieSign's `ISLR_447_all_rows.csv` contains 7,664 annotations, while the selected signer-split benchmark CSV contains 4,252 clips in 447 classes; its split summary records 3,412 annotations excluded by that benchmark selection. The selected CSV's 534 IDs not found at the `video_raw/<ID>.mp4` path do exist under `SignConnect/Videos` with matching basenames; 492 of those labels normalize identically to the SignConnect labels, and 356 are represented in the final manifest as SignConnect rows. This is a source/path provenance issue, not evidence that 534 videos are absent from disk.

The current RGB training entry point constructs its training dataset with `is_train=False`, disabling its per-video crop, color, and temporal-window augmentation; its later training loop still applies Gaussian embedding noise and temporal dropout. Confirm the exact historical invocation before attributing this code-path behavior to the released checkpoint.

The pose-TCN error summary found 614/920 errors. Its error rate was 66.70% for clips longer than 32 frames; confidence buckets were 82.44% error below 0.3, 60.47% from 0.3–0.6, and 23.17% above 0.6. These buckets are descriptive, not calibrated risk guarantees. The tuned fusion error summary found 580/920 errors.

The released RGB and pose paths use the same deterministic preprocessing at evaluation and inference: RGB samples 16 center-cropped frames from the 8–92% temporal window with ImageNet normalization; the pose TCN uses 32-frame uniform interpolation plus root/hand scale normalization. The legacy STGCN uses its original first-32-frame preprocessing. This difference is intentional and recorded by modality.

Run evaluation only when the local source videos and pose cache are available; the evaluator deliberately stops if an asset is missing rather than scoring a zero-filled fallback. Keep validation/test output directories separate so test predictions cannot overwrite the artifacts used to select fusion weights.

```bash
python scripts/evaluate.py --split val --output-dir results/val --modality rgb --checkpoint checkpoints_combined_resnet50/sign_model_best.pt
python scripts/evaluate.py --split val --output-dir results/val --modality skeleton --checkpoint checkpoints_skeleton/stgcn_dg_best_spatial_seed42_best.pt
python scripts/evaluate.py --split val --output-dir results/val --modality pose_tcn --checkpoint research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt
python scripts/tune_fusion.py --val-results-dir results/val --output results/fusion_weights.json
python scripts/evaluate.py --split test --output-dir results/test --modality rgb --checkpoint checkpoints_combined_resnet50/sign_model_best.pt
python scripts/evaluate.py --split test --output-dir results/test --modality skeleton --checkpoint checkpoints_skeleton/stgcn_dg_best_spatial_seed42_best.pt
python scripts/evaluate.py --split test --output-dir results/test --modality pose_tcn --checkpoint research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt
python scripts/evaluate.py --split test --output-dir results/test --modality fusion --checkpoint checkpoints_fusion/fusion_viesign10k_best.pt
python scripts/tune_fusion.py --val-results-dir results/val --test-results-dir results/test --output results/fusion_weights.json
python scripts/paired_bootstrap.py
python scripts/summarize_ablation.py --results-dir results/test
python scripts/error_analysis.py --predictions results/test/predictions_pose_tcn.csv --output results/test/error_summary_pose_tcn.md
python scripts/gradcam_rgb.py --video VSL_Dataset/VieSign-10K/VieSign10K/video_raw/A0001.mp4
```

The evaluator writes per-class CSV, confusion matrix, predictions, and compressed class-probability arrays. The probability arrays let `scripts/tune_fusion.py` search a 0.1-step simplex over RGB, skeleton, and pose-TCN probabilities on validation, then optionally score the selected weights on test. It emits `results/fusion_weights.json` plus `metrics_late_fusion.json` and `predictions_late_fusion.csv` in the test result directory. This is post-hoc score fusion and does not change the learned fusion checkpoint.

The evaluator includes seed/runtime metadata and a seeded percentile 95% bootstrap interval for top-1 accuracy. The error-analysis script reports top confusions, error rates for `<16`, `16–32`, and `>32` frame clips, confidence buckets, and the ten lowest-F1 classes. `scripts/summarize_ablation.py` emits the ablation and latency tables and derives random and train-majority baselines from the manifest. `scripts/capture_environment.py` writes the active environment to `requirements.lock`.

`scripts/paired_bootstrap.py` aligns prediction files by sample ID and reports paired bootstrap confidence intervals plus an exact McNemar p-value. `scripts/gradcam_rgb.py` exports a 4×4 Grad-CAM overlay grid for the RGB ResNet-50; treat it as a qualitative localization aid, not a causal explanation.

Run `python3 scripts/audit_evaluation_setup.py` first to record split counts, known-signer overlap, duplicate sample IDs, and label-map coverage in `results/evaluation_audit.json`; then run `python3 scripts/audit.py` to check preprocessing parity, pose normalization, and validation-fusion provenance. The audit can verify signer separation only for rows with signer metadata; it cannot establish that the full pooled split is cross-signer or that the models generalize to unseen signers.

For qualitative review, add `--export-frames` to `scripts/error_analysis.py`; it writes up to three representative errors per top confusion pair under the selected output directory. Add `--analyze-duration` to report error rate by clip-duration quartile. Missing source clips are explicitly counted and never replaced with synthetic imagery.

Result files are generated locally and intentionally excluded from the inference release until they have been independently reviewed.
