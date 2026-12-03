# Autonomous VSL Final Research Report - 2026-12-01

## Executive Result

The original 70.4138% v3 nearest-neighbor test result is not transcript-disjoint:
the v3 split allowed identical transcripts in multiple splits. Treat it as a
historical retrieval result, not evidence that the unseen-transcript target was
reached.

Current results remain below the requested targets:

1. Isolated video-to-text best frozen test: RGB + uniform Pose ensemble, 39.5652%
   Top-1 and 35.4845% Macro-F1.
2. Continuous recognition: validation-selected dilated CTC prefix beam test GER
   80.1021%, exact sequence accuracy 0.8044%, on 6,216 supported sequences
   (49.5931% vocabulary coverage). Still far below a usable recognition level.
3. Transcript-disjoint text-to-gloss: v4 retrieval exact accuracy 0.1384% at
   81.3168% coverage; validation-selected ByT5-small 12-epoch, 5e-5 greedy
   decoding yields 12.8869% / 13.2245% test exact accuracy (seeds 123/42).
   Both remain well below the 70% target.
4. Webcam replay request-to-response P95 was 106.978 ms in the previous
   benchmark and 199.246 ms in the latest 80-request run; both use RGB-only
   replay frames and exclude camera capture. The RGB+Pose endpoint returned
   HTTP 500 because installed MediaPipe 1.2.3 lacks `mp.solutions`, while
   `requirements.txt` pins 0.10.11. Live camera-to-text latency remains
   unmeasured; the host has no `/dev/video` device.

## Track A — Video-to-Text

### Incumbent

- RGB + 3-seed Pose TCN ensemble.
- Validation: Top-1 50.1680%, Macro-F1 45.5301%.
- Frozen test: Top-1 30.1087%, Macro-F1 28.5444%.

### Uniform Pose TCN v4

- Uniform 32-frame temporal resampling.
- Seed42 validation: Top-1 42.7772%, Macro-F1 38.2807%.
- Seed123 validation: Top-1 44.1209%, Macro-F1 39.8155%.
- Seed42 test: Top-1 33.2609%, Macro-F1 28.5196%.
- Seed123 test: Top-1 35.7609%, Macro-F1 32.7165%.
- Multi-seed test mean: Top-1 34.5109%, Macro-F1 30.6181%.

### RGB + Uniform Pose Ensemble

- Validation-selected 60% RGB / 40% uniform Pose.
- Validation: Top-1 48.9362%, Macro-F1 43.3486%.
- Frozen test: Top-1 39.5652%, Macro-F1 35.4845%.
- Rare test classes: 33.7423% accuracy.
- Frequent test classes: 42.7609% accuracy.
- Per-signer test accuracy: signer5 32.1586%, signer10 30.9677%, signer11 42.7746%, signer12 40.7407%; four tiny signers 0%.

This is the best frozen recognition recombination found, but it remains below the isolated-sign acceptance target of 50% Top-1 and 45% Macro-F1.

### Validation-selected logit calibration (not promoted)

- Validation-fitted RGB/Pose temperatures were 0.654460 / 0.923064. A fixed
  60/40 weighted-logit fusion improved validation Top-1/Macro-F1 from
  48.9362%/43.3486% to 50.7279%/46.1150%.
- One frozen-test evaluation then fell to 32.8261% Top-1 and 29.2951% Macro-F1,
  below the incumbent 39.5652%/35.4845%. This is evidence that validation
  calibration did not transfer to held-out signers; do not promote the
  calibrated candidate or tune from its test result.
- Validation and test were signer-disjoint in VieSign-10K. The calibrated
  report: `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion.json`;
  one-time test report:
  `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion_test.json`.

### Spatial augmentation (rejected on validation)

- One seed-42 uniform Pose TCN run with rotation/scale/translation/noise
  augmentation reached validation Top-1 22.6204% / Macro-F1 18.2003%, versus
  42.7772% / 38.2807% for the unaugmented seed-42 run. It stopped after 22
  epochs (10.53 s); test was not evaluated.
- Checkpoint/report:
  `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_spatial_aug_seed42_best.pt`,
  `research_reports/pose_temporal_uniform_v4/pose_temporal_uniform_v4_spatial_aug_seed42.json`.

### LO-Signer-Out

- Signer1 held-out Top-1 37.0370%, Macro-F1 21.7904%.
- Signer2 (158 held-out clips from training split) Top-1 39.8734%, Macro-F1 25.8585%.
- Signer9 held-out Top-1 25.0000%, Macro-F1 14.1299%.
- The split proves signer performance variance but not uniform generalization.

### Gap Diagnosis

Primary evidence:

- Validation 9 signers / test 8 signers.
- 90.48% validation rare-sample percentage / 97.72% test.
- FPS distributions are similar (median25).
- Test clips are longer and narrower than validation.
- Same pose cache remains finite and complete for every split.
- Test signers 5/10/11/12 dominate and vary strongly in accuracy.

## Track B — Webcam

Uniform Pose TCN seed123 model-only GPU benchmark:

- Mean 0.7064 ms/update
- p50 0.6859 ms/update
- p95 0.7403 ms/update
- 1415.66 updates/second

Replayed-video API benchmark (80 requests, 16 JPEG/base64 frames each):

- Earlier RGB-only run: client request-to-response p95 106.978 ms; server
  preprocessing/inference p95 86.094 ms.
- Latest RGB-only run: client request-to-response p95 199.246 ms; server
  preprocessing/inference p95 161.093 ms. Offline extraction of 16 frames:
  438.531 ms; JPEG/base64 encoding: 17.451 ms.
- No local `/dev/video*` device was available, so live camera capture and true
  camera-to-text latency remain unmeasured.

The replay benchmark includes request/response transfer, server decoding, resize,
inference, and serialization. It does not prove a stable live-camera pipeline.
The benchmark now accepts `--model` and `--output`; the old RGB+Pose route
(`spatial_dg`) failed with HTTP 500 because the installed MediaPipe 1.2.3
package lacks `mp.solutions`, while the repository requires 0.10.11. The
stronger RGB+Pose endpoint therefore remains unmeasured. Latest RGB report:
`research_reports/webcam_e2e_replay_benchmark_2026-12-02.json`.

## Track C — Text-to-Sign

### Alignment

- 84453 aligned TriViS rows.
- 11900 normalized transcripts.
- 11925 normalized gloss sequences.
- 12638 gloss tokens.
- 46 conflicting normalized transcript variants.
- Four sign groups and three views.

### Translation Baseline

- The original v3 split hashed normalized transcript plus group, so matching
  transcripts could occur in multiple splits. Its 70.4138% supported-row exact
  score and 99.8164% coverage are historical retrieval results, not a valid
  transcript-disjoint test result.
- Corrected v4 split groups by normalized transcript and excludes conflicting
  transcript/gloss pairs from exact evaluation. No transcript crosses splits.
- Validation-selected character TF-IDF retrieval: v4 test exact sequence accuracy
  0.1384% among 81.3168% covered examples; all-example exact accuracy 0.1125%.
- Character-level BiGRU-attention generation, two corrected seeds: v4 test exact
  sequence accuracy 7.1469% and 7.3720%; character error rates 33.4250% and
  34.3554%. The first seed-42 run is invalid because of a decoder index bug.
- Pretrained ByT5-small (pinned revision, BF16; 5e-5, six epochs, seeds 123/42):
  validation CER 27.7154% / 27.6163%, test exact accuracy 8.1598% / 8.1035%,
  test CER 28.4394% / 28.2570%. Both test results are transcript-disjoint and
  checkpoints were selected by validation CER.
- 12-epoch 5e-5 runs (seeds 123 / 42): validation CER 26.3558% / 26.4884% and
  validation exact accuracy 9.6392% / 9.0755% with beam 2. Validation-only beam
  sweeps selected greedy decoding for both seeds. The corresponding test exact
  accuracy is 12.8869% / 13.2245%, test CER 26.5252% / 26.7376%, and
  pipe-delimited segment error 53.7103% / 54.0334%. The same held-out split was
  also evaluated at beam 2 (exact 9.9043% / 10.1294%, CER 26.8289% / 26.6803%);
  test was not used for selection, but these are two decoding configurations on
  the same test split, not independent test samples. The validation-selected
  greedy protocol is the strongest generated-gloss result so far, but remains
  far below the exact target.
- ByT5 byte representability is not semantic coverage, and human intelligibility
  has not been evaluated. The report field `gloss_token_error_rate` is edit
  distance over pipe-delimited gloss segments (which may contain multiple words),
  not conventional word-level WER.
- A validation-only ByT5 learning-rate comparison (5e-5) improved validation
  CER to 27.7154% / 27.6163% at seeds 123 / 42. A frozen test evaluation of both
  selected checkpoints yielded exact accuracy 8.1598% / 8.1035% and CER
  28.4394% / 28.2570%. These results remain far below the 70% exact target and
  do not represent supported-motion coverage.
- Validation-only decoding sweep on the seed-123 5e-5 checkpoint: greedy
  (beam 1) exact accuracy 11.6122%, CER 27.7772%; beam 2 exact 9.2446%, CER
  27.7154%; beam 4 exact 8.4555%, CER 27.3832%. CER-selected beam 4 trades away
  exact accuracy. Test was not re-evaluated for this sweep. CLI inference smoke
  test returned `tôi | đi học | muốn.` for `Tôi muốn đi học.`; this is only an
  example output, not a quality evaluation.
- Validation-only decoding sweep on the 12-epoch seed-123 checkpoint: greedy
  (beam 1) exact 12.8523%, CER 26.3377%; beam 2 exact 9.6392%, CER 26.3558%;
  beam 4 exact 9.5265%, CER 26.5425%. Greedy is best on both validation exact
  match and CER. The seed-42 validation sweep replicates this: greedy exact
  13.2469%, CER 26.4536%; beam 2 exact 9.0755%, CER 26.4884%; beam 4 exact
  8.9628%, CER 26.5231%. Validation-selected greedy test results are exact
  12.8869% / 13.2245% and CER 26.5252% / 26.7376% for seeds 123 / 42. The
  held-out set also has earlier beam-2 evaluations; neither decoding setting
  was selected using test metrics.
- Multilingual mT5-small (revision
  `73fb5dbe4756edadc8fbe8c769b0a109493acf7a`), seed 123, six epochs, 5e-5,
  greedy decoding: validation exact accuracy 3.5513%, CER 38.7405%, and
  pipe-delimited segment error 70.0708%. No train/validation token truncation or
  unknown tokens; test was not evaluated because validation was not competitive
  with ByT5.
- The mT5-small 12-epoch validation-only follow-up (same revision, seed, and
  learning rate) improved to validation exact accuracy 6.8207%, CER 31.6450%,
  and pipe-delimited segment error 61.1693% at epoch 11. It remains worse than
  ByT5 greedy validation (12.8523% exact, CER 26.3377%); no test evaluation was
  performed. Its validation-only beam sweep selected beam 4 by CER (exact
  6.2570%, CER 30.5840%); beam 1 achieved higher exact accuracy 6.8207% at CER
  31.6450%. This remains uncompetitive, and no mT5 test evaluation was done.
- Compute comparison from completed 12-epoch runs: ByT5 took 5,525.07 seconds
  (460.4 s/epoch average; 21.93 train+validation samples/s overall); mT5 took
  3,820.88 seconds (318.4 s/epoch; 31.70 samples/s). These reports did not
  record individual epoch durations, GPU utilization, or peak VRAM. Per-epoch
  losses and validation metrics were recorded. No runs will be repeated just
  to collect missing resource telemetry.
- Fair retrieval comparison uses the corrected transcript-disjoint v4 clean
  validation split (1,774 unique transcripts): character-TF-IDF retrieval has
  0.1392% exact sequence accuracy among 81.0034% covered examples and 0.1127%
  across all examples. The historical 70.4138% retrieval result was from v3,
  whose split allows identical transcripts across splits, so it is not a
  comparable baseline and does not substantiate transcript-disjoint quality.
- The interrupted ByT5 18-epoch run is not resumed under the compute-efficient
  policy; it produced no completed report and no test evaluation.

These are separate retrieval and generated-translation metrics. Byte-tokenizer
representability is not semantic coverage.

### Motion Planning and Rendering

- 12638 glosses indexed.
- 131049 real source entries.
- The planner rejects unsupported glosses and records pose key, transcript, group, view, scene, fps, duration and source shard.
- Interpolation is explicitly labeled.
- Continuous example `tôi | lớp | 12 | học` produced a 96-frame, 3.2-second MP4.
- MP4: `research_outputs/text_to_sign/continuous_v3.mp4`

### Continuous Recognition

TriViS CTC v4 was trained from the sharded feature cache, with validation-selected
checkpointing and a single held-out test evaluation. A dilated residual temporal
encoder was then trained once on the same transcript-disjoint split:

- Baseline test: 6,216 supported sequences; GER 86.1907%; exact sequence
  accuracy 0.1448%.
- Dilated model test: GER 81.5275%; exact sequence accuracy 0.6757%. This is a
  4.6632 percentage-point GER reduction and 0.5309-point exact-accuracy gain
  over baseline on the same supported test subset.
- Test gloss-vocabulary coverage: 49.5931%; sequences containing glosses absent
  from training were excluded and coverage is reported.
- Dilated validation: GER 81.6110%; exact sequence accuracy 0.4595%, on 6,093
  supported sequences (48.4494% coverage).
- Validation-selected prefix beam (width 8, top-8 nonblank candidates, no LM)
  reduced validation GER to 80.3307% and raised exact accuracy to 0.6729%.
  A training-only bigram LM did not improve GER. A 16/16 beam gave GER 80.2702%
  at 53.40 s versus 44.89 s for 8/8; the 0.0605-point difference was not worth
  the extra decoding time.
- One-time frozen-test result for 8/8: GER 80.1021%, exact 0.8044%, compared
  with paired greedy 81.5241% / 0.6757% on the same supported examples.
- Character-level CTC raised validation support to 83.4924%, but its best
  validation GER was 99.9558% with 0% exact accuracy; it stopped after five
  epochs / 32.39 s, and test inference was not run. Its 95th-percentile minimum
  CTC target length is 59 frames, motivating a separate higher-frame cache
  experiment.
- The 96-frame character CTC run raised validation support to 99.9523%, but
  selected-checkpoint GER was 100.0137% / exact 0% at epoch 1. Its lowest raw
  GER was 99.9468% at epoch 3, but the improvement (0.000669) was below the
  configured `min_delta=0.001` and did not update the checkpoint. It
  early-stopped after four epochs / 50.37 s; peak allocated/reserved VRAM was
  191.03 / 238 MiB, mean GPU utilization 84.00%. No test inference was run;
  stop this target representation. The validation-selected gloss CTC 8/8
  beam had GER 80.3307% / exact 0.6729% on 6,093 supported examples (48.4494%
  coverage); supports differ, so this is not a paired comparison.
- Subword CTC (training-only 512-piece SentencePiece BPE) achieved full
  validation coverage. With 96 frames, seed123 greedy/8-8 acoustic beam scored
  GER 86.1706% / 84.5545%, exact 0.5487% / 0.6918%. On the 6,093-row
  gloss-baseline common validation support, the BPE beam scored GER 79.1276% /
  exact 1.3950%, versus gloss CTC beam 80.3307% / 0.6729%. Seed42 replicated
  the direction: full validation beam GER 83.9713%, exact 0.7475%; common
  subset GER 78.2068%, exact 1.5263%. A controlled 48-frame run with the
  identical tokenizer reached only 99.4752% support and greedy GER 89.2013%.
- One-time test evaluation of seed123 96-frame BPE 8/8 beam: 100% coverage,
  GER 84.8288%, exact 0.3510%; paired greedy was 86.3266% / 0.2553%. The
  previous gloss model's test score (80.1021% GER / 0.8044% exact) covered only
  49.5931%, so the test aggregates use different supported subsets. This does
  not establish a general test accuracy improvement; no seed42 or 48-frame
  test inference was run.
- Transcript-disjoint, but not group/view-disjoint; it does not establish
  signer-independent continuous recognition.

The dilated model used 16 epochs, batch size 64, one seed, and no test-based
selection. Training took 297.14 s (about 18.6 s/epoch); mean measured GPU
utilization was 92.94%, peak process-allocated VRAM 718.6 MiB, and peak reserved
VRAM 854 MiB. Per-epoch loss, validation metrics, throughput, utilization, and
memory are in `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123.json`.
Frozen-test evaluation:
`research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best_test_evaluation.json`.
This is a measurable but still weak improvement, not a deployment-ready
continuous recognizer.

## Model Artifacts

- Uniform Pose TCN seed123: `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt`
- Uniform Pose TCN seed42: `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt`
- LOSO signer1: `research_checkpoints/pose_loso/pose_tcn_loso_signer1_seed42_best.pt`
- LOSO signer2: `research_checkpoints/pose_loso/pose_tcn_loso_signer2_seed42_best.pt`
- LOSO signer9: `research_checkpoints/pose_loso/pose_tcn_loso_signer9_seed42_best.pt`
- Spatial-augmented pose candidate (rejected on validation):
  `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_spatial_aug_seed42_best.pt`
- RGB+Pose ensemble: `research_checkpoints/uniform_pose_rgb_ensemble/uniform_pose_rgb_ensemble_seed12342.pt`
- Dilated TriViS CTC checkpoint:
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best.pt`
- Dilated CTC training/test reports:
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123.json`,
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best_test_evaluation.json`
- CTC prefix-beam validation/test reports:
  `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam_validation.json`,
  `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam_test_once.json`,
  `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam16_top16_validation.json`
- Character CTC checkpoint/report (candidate rejected on validation):
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_v1_validation_seed123_best.pt`,
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_v1_validation_seed123.json`
- 96-frame CTC cache and validation report:
  `data/processed/trivis_ctc_shards_96f/ctc_shard_cache_summary.json`,
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_96f_v1_validation_seed123.json`
- Subword CTC 96-frame seed123/42 and 48-frame seed123 checkpoints/reports:
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_96f_bpe512_v1_validation_seed123_best.pt`,
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_96f_bpe512_v1_validation_seed42_best.pt`,
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_48f_bpe512_v1_validation_seed123_best.pt`,
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_96f_bpe512_v1_validation_seed123.json`,
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_96f_bpe512_v1_validation_seed42.json`,
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_48f_bpe512_v1_validation_seed123.json`
- Subword CTC prefix-beam reports:
  `research_reports/trivis_ctc_v4/subword_ctc_96f_bpe512_v1_prefix_beam_common_validation.json`,
  `research_reports/trivis_ctc_v4/subword_ctc_96f_bpe512_v1_prefix_beam_validation_seed42.json`,
  `research_reports/trivis_ctc_v4/subword_ctc_96f_bpe512_v1_prefix_beam_test_once.json`
- Video fusion calibration reports (candidate rejected after test regression):
  `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion.json`,
  `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion_test.json`
- ByT5-small seed123: `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_bf16_best.pt`
- ByT5 seed123 report: `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_bf16.json`
- ByT5 seed42 report: `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_bf16.json`
- ByT5 seed123/42 at 5e-5 checkpoints:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_validation_best.pt`,
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5_best.pt`
- ByT5 5e-5 reports:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_test_evaluation.json`,
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5.json`
- ByT5 inference: `scripts/inference/predict_trivis_byt5_v4.py`
- ByT5 checkpoint evaluator: `scripts/evaluation/evaluate_trivis_byt5_v4_checkpoint.py`
- ByT5 validation beam sweep: `scripts/evaluation/evaluate_trivis_byt5_v4_beam_sweep.py`
- ByT5 longer-schedule seed123 checkpoint/report:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_12ep_validation_best.pt`,
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_12ep_validation.json`
- ByT5 longer-schedule seed42 checkpoint/report:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5_12ep_best.pt`,
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5_12ep.json`
- ByT5 longer-schedule seed123 test evaluation:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_12ep_test_evaluation.json`
- ByT5 longer-schedule validation-selected greedy test evaluations:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_12ep_test_beam1.json`,
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed42_lr5e5_12ep_test_beam1.json`
- Text-to-sign manifest: `adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv`
- Gloss-motion index: `adapters/trivis_sequence/v3/gloss_motion_index.json`
- Text-to-sign report: `TEXT_SIGN_V3_REPORT_2026-12-01.md`
- Artifact SHA256 manifest: `assets/metadata/research_artifacts_manifest.json`

## Reproducible Commands

```bash
python3 -m scripts.training.train_pose_temporal_uniform_v4 --seed 123 --epochs 50 --patience 10 --batch-size 64 --test
python3 -m scripts.evaluation.evaluate_uniform_pose_rgb_ensemble
python3 -m scripts.evaluation.evaluate_uniform_pose_rgb_ensemble_detailed
python3 -m scripts.training.train_pose_loso_research --heldout-signer 1 --seed 42 --epochs 50 --patience 10 --batch-size 64
python3 -m scripts.training.train_pose_loso_research --heldout-signer 9 --seed 42 --epochs 50 --patience 10 --batch-size 64
python3 -m scripts.training.train_text_sign_v3_baselines
python3 -m scripts.inference.trivis_motion_planner_v3
python3 -m scripts.inference.trivis_continuous_renderer_v3
python3 -m scripts.evaluation.benchmark_webcam_pose_v5
python3 -m scripts.training.train_trivis_byt5_v4 --seed 123 --epochs 6 --patience 2 --batch-size 4 --gradient-accumulation-steps 8 --learning-rate 2e-5 --max-source-length 192 --max-target-length 160 --max-new-tokens 160 --num-beams 2 --tag byt5_small_seed123_bf16 --test
python3 -m scripts.inference.predict_trivis_byt5_v4 --text "Tôi muốn đi học."
python3 -m scripts.evaluation.evaluate_trivis_byt5_v4_checkpoint --checkpoint research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_validation_best.pt --split test --batch-size 4 --report research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_test_evaluation.json
python3 -m scripts.evaluation.evaluate_trivis_byt5_v4_beam_sweep --checkpoint research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_validation_best.pt --batch-size 4 --beams 1 2 4 --report research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_validation_beam_sweep.json
python3 -m scripts.training.train_trivis_byt5_v4 --seed 123 --epochs 12 --patience 3 --batch-size 4 --gradient-accumulation-steps 8 --learning-rate 5e-5 --max-source-length 192 --max-target-length 160 --max-new-tokens 160 --num-beams 2 --tag byt5_small_seed123_lr5e5_12ep_validation
```

## Remaining Limitations

- Isolated acceptance targets are not met: test 39.5652% Top-1 and 35.4845% Macro-F1 for RGB+uniform pose.
- Continuous CTC remains poor despite a modest decoding gain (best paired test
  GER 80.1021%, exact accuracy 0.8044%, only 49.5931% vocabulary coverage).
- Real browser-camera end-to-end latency and sentence stability are not measured.
- Text-to-sign remains retrieval plus interpolation, not generative sign synthesis.
- Multi-seed model selection is insufficient for full acceptance; more LOSO signers and source-disjoint tests are required.
