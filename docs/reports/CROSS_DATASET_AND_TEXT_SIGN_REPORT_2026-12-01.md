# Cross-Dataset and Text-to-Sign Research Report - 2026-12-01

## Validation-Test Gap Diagnosis

### VieSign-10K

- Train: 2962 samples, 22 signers, 420 classes.
- Validation: 893 samples, 9 signers, 386 classes.
- Test: 920 samples, 8 signers, 419 classes.
- Validation rare-sample percentage: 90.48%.
- Test rare-sample percentage: 97.72%.
- Test dominant signers: 227, 173, 162, 155 samples.
- Ensemble per-signer test accuracy: signer10 14.19%, signer5 23.79%, signer11 26.01%, signer12 27.16%.
- No meaningful FPS shift: train/val/test median FPS 25.
- Test median clip duration 3.937s vs 2.870s validation.
- Test median width 446px vs 524px validation.
- Conclusion: signer distribution shift and split imbalance are stronger explanations than FPS or brightness. Preprocessing is finite and consistent, but test clips are longer and narrower.

### Multi-VSL DWPose

- Train: 2151 samples, 22 signers, 100 classes.
- Validation: 383 samples, 3 signers.
- Test: 587 samples, 5 signers.
- The validation/test are signer-disjoint and balanced poorly by signer sample count.
- Test per-signer accuracy ranges from 9.00% to 55.05%.
- Conclusion: this split does not represent an evenly distributed signer population, so validation-to-test comparison is weak even with isolated signing.

## Cross-Dataset RGB Result

- VieSign 2962 train + SignConnect 199 overlap train + ViSignLanguage 350 overlap train.
- VieSign validation is unchanged and external validation is excluded.
- Frozen ResNet50 16-frame Temporal Transformer validation: 42.1053% Top-1, 39.3752% Macro-F1.
- This improves over a VieSign-only Temporal Transformer seed 42 (39.6417%) but remains below the RGB + Pose TCN ensemble (50.1680%).
- Checkpoint: `research_checkpoints/rgb_crossdataset_full/rgb_temporal_crossdataset_full_seed42_best.pt`
- Report: `research_reports/rgb_crossdataset_full/rgb_temporal_crossdataset_full_seed42.json`

## TriViS Text-to-Gloss-to-Pose

TriViS has synchronized sentence text, ordered gloss metadata, pose arrays, fps, view, group, and duration in each Parquet row.

- 169 shards
- 84453 usable rows
- 11913 unique transcripts
- 11962 unique gloss sequences
- 14131 unique gloss tokens
- Repeated transcript split: 58662 train, 12873 validation, 12918 test
- Exact transcript lookup held-out sequence accuracy: 0.0%
- Exact lookup is conservative: unknown text is unsupported instead of invented.

Prototype:

- Script: `scripts/inference/trivis_retrieval_prototype.py`
- Supported example: “Tôi học lớp 12.” → `Tôi | lớp | 12 | học`
- Source pose key: `train/Group1/Buoi_1/Front/0101_group1_00101_front_lab_006.mp4`
- Unsupported example: returns no glosses and no pose key.

This is retrieval-based text-to-sign. It does not synthesize continuous motion or translate unseen Vietnamese into new VSL grammar.

## VOYA_VSL

- 161 NPZ files, but 4363 labels in region-variant form.
- 3314 normalized base labels.
- 271 exact normalized labels overlap VieSign.
- The NPZ sequences use 60 frames and 1605 features.
- Usable for pose pretraining/domain adaptation and region-normalized gloss mapping.
- Signer identity and split metadata need separate conversion before cross-dataset finetuning.

## VSL-25K and VSL-v2

- VSL-25K: 25,000 images in 25 class folders.
- VSL-v2: 58,439 images in 25 class folders.
- Ready for static image representation pretraining and exact 25-label adapters.
- Label overlap with VieSign should be normalized class-by-class and never inferred from folder names alone.

## ViSignLanguage-Video

- 3100 train rows and 775 val rows are available in ZIP.
- 350 exact-overlap VieSign clips were extracted and used in the full RGB cross-dataset pilot.
- Public/private test labels remain separate and were not used for tuning.

## Dataset Limitations

- ViSL-News has video and text segments but no verified sign gloss/frame boundaries.
- Parallel-Corpus text pairs are translations/gloss variants, not synchronized video or pose.
- HamNoSys/SiGML is representation data, not synchronized VSL motion.
- TriViS is synchronized for text/gloss/pose but uses 84,453 samples and 14,131 gloss tokens; a generative model needs much more control over gloss normalization and sign grammar.
