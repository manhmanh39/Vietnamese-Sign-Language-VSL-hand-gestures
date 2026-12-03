# Recognition and Text-to-Sign v2 Report - 2026-12-01

## Recognition: Leave-One-Signer-Out

### Signer 1 LOSO

- Train excluding signer: 2665 clips
- Validation excluding signer: 893 clips
- Held-out signer: 297 clips
- Validation: Top-1 40.3136%, Top-3 51.0638%, Top-5 57.1109%, Macro-F1 37.2375%
- Held-out signer: Top-1 37.0370%, Top-3 57.9125%, Top-5 62.9630%, Macro-F1 21.7904%
- Checkpoint: `research_checkpoints/pose_loso/pose_tcn_loso_signer1_seed42_best.pt`

### Signer 9 LOSO

- Train excluding signer: 2634 clips
- Validation excluding signer: 893 clips
- Held-out signer: 328 clips
- Validation: Top-1 35.2744%, Top-3 49.7200%, Top-5 54.6473%, Macro-F1 32.8517%
- Held-out signer: Top-1 25.0000%, Top-3 37.5000%, Top-5 44.2073%, Macro-F1 14.1299%
- Checkpoint: `research_checkpoints/pose_loso/pose_tcn_loso_signer9_seed42_best.pt`

### Interpretation

LOSO performance varies substantially by held-out signer. Signer 1 generalizes better than signer 9, so the result supports the signer-distribution-shift explanation but not a uniform signer-generalization improvement. More LOSO signers are needed before a cross-signer mean/std is treated as definitive.

## Text-to-Sign v2

TriViS provides 84453 synchronized text/gloss/pose rows across 169 Parquet shards.

### Exact and Semantic Retrieval

- Exact transcript lookup and semantic char-n-gram retrieval are implemented.
- Validation threshold sweep was used only for threshold selection.
- Selected threshold: 0.60.
- Frozen test coverage: 38.5044%.
- Frozen test exact sequence accuracy among supported rows: 0.0%.
- Unsupported text is rejected instead of inventing motion.

The semantic prototype handles a valid paraphrase:

- Input: `Mình đang học lớp 12`
- Returned source: `Tôi học lớp 12.`
- Similarity: 0.729197
- Gloss: `Tôi | lớp | 12 | học`
- Pose key: `train/Group1/Buoi_1/Front/0101_group1_00101_front_lab_006.mp4`

### Ordered Pose MP4

- The supported pose key was resolved in the TriViS Parquet source.
- Renderer resamples pose/body/hand sequences to 32 frames and writes MP4.
- Output: `research_outputs/text_to_sign/t2s_supportive.mp4`
- Duration: 1.067 seconds
- Size: 250004 bytes
- Decoded frames: 32
- Pixel variance: 22.4255 standard deviation

This is retrieval-based motion rendering. It is not a generative gloss-to-pose or continuous motion model.

## Cross-Dataset RGB Update

- VieSign + SignConnect + ViSignLanguage validation: 42.1053% Top-1, 39.3752% Macro-F1.
- This remains below the RGB + Pose TCN ensemble's 50.1680% validation and is not promoted.

## Artifacts

- LOSO signer1 report: `research_reports/pose_loso/pose_tcn_loso_signer1_seed42.json`
- LOSO signer9 report: `research_reports/pose_loso/pose_tcn_loso_signer9_seed42.json`
- LOSO checkpoints: `research_checkpoints/pose_loso/`
- Semantic retrieval report: `research_reports/text_to_gloss/trivis_semantic_retrieval_evaluation.json`
- Semantic retrieval script: `scripts/inference/trivis_semantic_retrieval_v2.py`
- Pose renderer: `scripts/inference/trivis_pose_renderer_v2.py`
- Rendered MP4: `research_outputs/text_to_sign/t2s_supportive.mp4`
