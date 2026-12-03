# VSL Model Research Report - 2026-12-01

## Scope

This report covers model training and evaluation only. Backend, frontend, API, Docker, and deployment are not claimed or modified for model research.

## Current follow-up results (2026-12-01)

- Current frozen isolated-sign benchmark: RGB + uniform Pose ensemble, test Top-1
  39.5652%, Macro-F1 35.4845%; the requested 50% / 45% targets remain unmet.
- The best transcript-disjoint TriViS v4 result uses validation-selected CTC
  prefix beam (width 8, top-8 nonblank candidates, no LM): paired test GER
  80.1021% and exact sequence accuracy 0.8044% on 6,216 supported sequences;
  gloss-vocabulary coverage remains 49.5931%. The split is not group/view-disjoint.
- Webcam endpoint replay: client request-to-response p95 106.978 ms; this excludes
  live camera capture. No local camera device was available.
- Transcript-disjoint v4 text-to-gloss retrieval reaches 0.1384% test exact
  accuracy at 81.3168% coverage. Best generated text exact accuracy is now
  ByT5-small 5e-5 at 8.1598% / 8.1035% test for seeds 123 / 42.
- The historical v3 70.4138% text-to-gloss retrieval result is not transcript-
  disjoint and must not be used to claim that target.
- Pinned ByT5-small seeds 123 and 42 on the corrected v4 split: validation CER
  30.7437% / 31.1583%, exact accuracy 6.7080% / 6.3698%; test CER 30.9492% /
  31.2254%, gloss-token error rate 60.8401% / 61.3893%, exact accuracy 6.1339%
  for both seeds (1,777 examples each). Exact accuracy trails the best corrected
  character-level generator (7.3720%), while CER is lower. The byte tokenizer's
  representability is not semantic coverage. The reported gloss-token error rate
  is edit distance over pipe-delimited gloss segments, not word-level WER.
- A validation-only ByT5 5e-5 comparison at seed 123 improved CER to 27.7154%;
  seed 42 replicated at 27.6163%. Once selected on validation, test exact
  accuracy was 8.1598% / 8.1035% and test CER 28.4394% / 28.2570%.
- A longer 12-epoch seed-123 5e-5 validation-only run reached CER 26.3558% at
  epoch 11. Seed-42 replication reached validation CER 26.4884%. Their test
  exact accuracy is 9.9043% / 10.1294% and test CER 26.8289% / 26.6803% for
  seeds 123 / 42 using beam 2. Validation-only beam sweeps independently
  selected greedy decoding for both seeds; subsequent test exact accuracy is
  12.8869% / 13.2245% and CER 26.5252% / 26.7376% for seeds 123 / 42. The same
  held-out test set was evaluated at both decoding settings, so they are not
  independent test results and were not used to select decoding. Greedy is the
  current validation-selected best generated-gloss result, still far below the
  70% target.
- These generated text outputs remain below target; the byte-tokenizer's input
  representability is not semantic coverage. Gloss-token errors are edit
  distance over pipe-delimited segments, not word-level WER.

Details and the active resume command are in [NEXT_ACTION.md](../plans/NEXT_ACTION.md).

## Frozen incumbent on VieSign-10K

- RGB + 3-seed Pose Temporal CNN ensemble
- RGB weight 0.75 / Pose TCN weight 0.25
- Validation: Top-1 50.1680%, Top-3 65.0616%, Top-5 69.7648%, Macro-F1 45.5301%
- Untouched VieSign test: Top-1 30.1087%, Top-3 40.5435%, Top-5 46.4130%, Macro-F1 28.5444%
- RGB checkpoint: `checkpoints_combined_resnet50/sign_model_best.pt`
- Pose checkpoints: `checkpoints_temporal_transformer/tcn/pose_temporal_tcn_seed42_best.pt`, `seed123`, `seed2024`
- Existing test result is retained as the benchmark, not used for new model selection.

## New model candidates

### R(2+1)D-18 pretrained on Kinetics-400

- Script: `scripts/training/train_r2plus1d_viesign.py`
- Dataset/split: VieSign-10K fixed train/val/test
- Seed: 42
- Result after epoch 1: validation Top-1 0.1120%, Top-3 0.7839%, Top-5 1.7917%, Macro-F1 0.0014%
- Status: discarded after the first epoch because it was far below all existing RGB baselines.
- Checkpoint: `research_checkpoints/r2plus1d/r2plus1d18_seed42_best.pt`
- Limitation: end-to-end video decoding and only 16-frame Kinetics transfer were insufficient for immediate fine-tuning.

### Pose Temporal Transformer

- Script: existing `scripts/training/train_pose_temporal_transformer.py`
- Seed: 123
- Validation temporal-only: Top-1 42.5532%, Top-3 56.9989%, Top-5 63.0459%, Macro-F1 37.7261%
- Hybrid validation: Top-1 45.8007%, Macro-F1 40.3997%
- Status: below incumbent RGB + TCN ensemble validation score and not promoted.
- Checkpoint: `checkpoints_temporal_transformer/transformer/pose_temporal_transformer_seed123_best.pt`

### Anatomical ST-GCN v2

- Script: `scripts/training/train_stgcn_v2_research.py`
- Seed: 123
- Validation after epoch 10: Top-1 5.8231%, Top-3 15.1176%, Top-5 21.5006%, Macro-F1 3.2309%
- Status: discarded early for no competitive learning curve.
- Checkpoint, if emitted: `research_checkpoints/stgcn_v2/stgcn_v2_seed123_best.pt`

### Frozen RGB + ST-GCN probability fusion

- Script: `scripts/training/train_multimodal_research.py`
- Validation-selected RGB weight 0.85 / skeleton weight 0.15
- Validation: Top-1 25.7559%, Top-3 41.3214%, Top-5 48.7122%, Macro-F1 23.2049%
- Status: discarded; below incumbent and several RGB/pose baselines.
- Checkpoint: `research_checkpoints/multimodal/frozen_probability_fusion_seed123.pt`

### SignConnect cross-dataset RGB Temporal Transformer

- Script: `scripts/training/train_rgb_crossdataset_research.py`
- Training: 2962 VieSign train clips + 199 SignConnect explicit-overlap train clips
- SignConnect validation excluded; selection remained on VieSign validation only
- Seed: 42
- Validation: Top-1 41.7693%, Top-3 55.3191%, Top-5 62.0381%, Macro-F1 39.0326%
- Status: better than standalone RGB Temporal Transformer seed 42 (39.6417%), but 8.399 points below incumbent validation Top-1 and not promoted.
- Checkpoint: `research_checkpoints/rgb_crossdataset/rgb_temporal_signconnect_seed42_best.pt`

### DWPose 54-joint hand+body Temporal CNN

- Script: `scripts/training/train_dwpose_tcn_research.py`
- Dataset: `VSL_Dataset/Multi-VSL-front-skeleton`, 100 classes
- Split: 2151 train, 383 validation, 587 test
- Signer-disjoint: 22 train, 3 validation, 5 test signers
- Two-seed validation:
  - Seed 42: Top-1 41.7755%, Top-3 60.5744%, Top-5 68.6684%, Macro-F1 39.8397%
  - Seed 123: Top-1 41.7755%, Top-3 61.0966%, Top-5 68.9295%, Macro-F1 39.3888%
  - Mean: Top-1 41.7755%, Macro-F1 39.6143%
  - Standard deviation: Top-1 0.0000%, Macro-F1 0.2255%
- Untouched seed-42 test: Top-1 26.4055%, Top-3 39.8637%, Top-5 47.8705%, Macro-F1 26.1271%
- Per-signer test: signer27 10.6796%, signer28 55.0459%, signer29 17.6136%, signer30 9.0000%, signer31 44.4444%
- Checkpoints:
  - `research_checkpoints/dwpose_tcn/dwpose_tcn_seed42_best.pt`
  - `research_checkpoints/dwpose_tcn/dwpose_tcn_seed123_best.pt`
- Per-class report: `research_reports/dwpose_tcn/dwpose_tcn_seed42.json`

## Realtime-compatible benchmark

- Architecture: DWPose 54-joint hand+body Temporal CNN
- Device: CUDA / RTX 3060 12GB
- Batch: 64
- Mean latency: 0.4653 ms/sample
- p50: 0.0339 ms/sample
- p95: 3.8470 ms/sample
- Throughput: 2149.21 samples/second
- Peak VRAM: 29.40 MB
- Benchmark report: `research_reports/dwpose_tcn/dwpose_seed42_benchmark.json`

These model-only latencies do not include webcam capture, DWPose extraction, browser transfer, or end-to-end UI latency.

## Recent signer-generalization checks

- One training-only leave-one-signer-out fold for signer2 (158 held-out clips;
  signer2 belongs to the training split, not official validation/test) reached
  39.8734% Top-1 and 25.8585% Macro-F1. Validation on other signers was 40.7615%
  / 36.7858%. This complements earlier held-out-train-signer results for signer1
  (37.0370% / 21.7904%) and signer9 (25.0000% / 14.1299%); the small set shows
  substantial signer variance, not a population-wide estimate.
- One seed-42 uniform Pose TCN run added the existing rotation/scale/translation/
  noise augmentation, preserving invisible-joint masking and recomputing
  velocity/acceleration. Validation fell to 22.6204% Top-1 / 18.2003% Macro-F1
  versus the unaugmented seed-42 result 42.7772% / 38.2807%. It stopped after
  22 epochs (10.53 s); test was not evaluated and this candidate is rejected.
  Checkpoint/report:
  `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_spatial_aug_seed42_best.pt`,
  `research_reports/pose_temporal_uniform_v4/pose_temporal_uniform_v4_spatial_aug_seed42.json`.

## Continuous sign recognition

The ViSL-News caveat below remains: its text/media pairing does not provide
verified gloss alignments. Separately, TriViS sentence-level gloss sequences do
support a CTC baseline. The transcript-disjoint v4 CTC model has 86.1907% test
gloss error rate and 0.1448% exact sequence accuracy, with 49.5931% training-
vocabulary coverage. This is a completed but unsuccessful result, and its split
does not hold out groups or views. See
`research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_longer_seed123_best_test_evaluation.json`.
The dilated residual temporal follow-up improved validation GER from 86.3192%
to 81.6110% and exact sequence accuracy from 0.1641% to 0.4595%. Its one
validation-selected frozen-test result is GER 81.5275%, exact 0.6757%, on the
same 6,216 supported test sequences. Coverage remains 49.5931%; signer/group/
view-independent continuous recognition is not established.
The run used one seed and 16 epochs, taking 297.14 s (18.6 s/epoch); measured
mean GPU utilization was 92.94%, peak allocated VRAM 718.6 MiB, and peak
reserved VRAM 854 MiB. Per-epoch loss, validation, throughput, GPU utilization,
and memory are in
`research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123.json`.
Its test report is
`research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best_test_evaluation.json`.
On the full supported validation set, CTC prefix beam (width 8, top-8
nonblank candidates) reduced GER from the paired greedy 81.6144% to 80.3307%
and raised exact sequence accuracy from 0.4595% to 0.6729%. The wider 16/16
beam reached 80.2702% GER but had the same exact accuracy and took 53.40 s
versus 44.89 s for all three 8/8 LM-weight settings; the 0.0605-point GER gain
does not justify the added cost. The training-only bigram LM did not improve
GER (weights 0.15 / 0.30 yielded 81.3523% / 83.2544%). Validation selected
8/8 with LM weight 0.0. Its one-time test evaluation yielded GER 80.1021% and
exact accuracy 0.8044%, versus paired greedy 81.5241% / 0.6757%, on the same
6,216 supported examples. The earlier standalone checkpoint report lists
81.5275% greedy GER; the paired re-evaluation is used for the decoder
comparison. This is a decoding improvement, not a new trained checkpoint.
Reports:
`research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam_validation.json`,
`research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam_test_once.json`,
and `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam16_top16_validation.json`.

A character-level CTC experiment addressed gloss-token OOVs with 122 training
characters plus a gloss separator. Validation support rose to 83.4924%, but
the 48-frame model's best GER was 99.9558% with 0% exact sequence accuracy.
It early-stopped after five epochs (32.39 s); no test inference was performed.
Character targets have a 95th-percentile minimum CTC length of 59 frames, so
the current 48-frame representation may be too compressed. Report:
`research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_v1_validation_seed123.json`.
A separate 96-frame cache (169 shards, 84,453 rows) raised validation support
to 99.9523%, but selected-checkpoint GER was 100.0137% with 0% exact accuracy
(epoch 1). The lowest raw GER across the four epochs was 99.9468% at epoch 3,
but its 0.000669 improvement did not meet `--min-delta 0.001`, so that epoch
did not replace the checkpoint. The run early-stopped after four epochs /
50.37 s; peak allocated/reserved VRAM was 191.03 / 238 MiB and mean GPU
utilization 84.00%. No test inference was run. This rejects the character
target CTC approach despite its higher coverage. For comparison, the
validation-selected gloss CTC 8/8 beam scored GER 80.3307% / exact 0.6729% on
6,093 supported examples (48.4494% coverage). The coverage sets differ, so
these are not paired metrics; the character candidate is nevertheless
substantially worse in aggregate validation recognition.
Cache summary:
`data/processed/trivis_ctc_shards_96f/ctc_shard_cache_summary.json`;
report:
`research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_96f_v1_validation_seed123.json`.

### Subword CTC follow-up

To retain open-vocabulary coverage without character-level target lengths, a
512-piece SentencePiece BPE tokenizer was trained only on training glosses and
used with a dedicated gloss separator. The tokenizer model is byte-fallback
enabled and identical across the 48-frame and 96-frame runs.

- 96-frame seed 123: 100% validation support; selected epoch 14, greedy GER
  86.1706%, exact 0.5487%. Greedy 8/8 acoustic prefix beam improved full
  validation to GER 84.5545%, exact 0.6918%.
- On the 6,093-row subset supported by gloss CTC, BPE 8/8 beam scored GER
  79.1276%, exact 1.3950%, versus gloss CTC 8/8 at 80.3307% / 0.6729%.
  This is a validation-only common-subset comparison.
- Seed-42 replication: full-validation greedy GER 85.3929%, exact 0.5725%;
  8/8 beam 83.9713%, exact 0.7475%. On the same 6,093-row common subset, the
  beam reached GER 78.2068%, exact 1.5263%. No test inference for seed 42.
- Controlled 48-frame run with the identical tokenizer: 99.4752% support,
  greedy GER 89.2013%, exact 0.3357%. The 96-frame representation was better
  on validation for both support and GER.
- A single frozen-test evaluation was run for the validation-selected
  seed-123 96-frame 8/8 beam: coverage 100%, GER 84.8288%, exact 0.3510%.
  Paired greedy was 86.3266% / 0.2553%. The prior gloss CTC test score
  (80.1021% GER / 0.8044% exact) covers only 49.5931%; these aggregate test
  scores are not on the same supported subset. Do not select or tune using
  either test result.

The seed-123 96-frame run took 226.91 s for 16 epochs (mean GPU utilization
86.03%, peak allocated/reserved memory 233.13 / 306 MiB). The seed-42
replication took 223.62 s (87.05% mean utilization). Its validation result
supports the common-subset improvement across seeds, but overall GER remains
weak and the one-time full-test result does not establish a general test
improvement over the partial-coverage gloss model.

## Text-to-sign generation

The TriViS parallel corpus supports text-to-gloss experiments, not synchronized
gloss-to-motion generation. On the corrected transcript-disjoint v4 split, TF-IDF
retrieval reaches 0.1384% exact accuracy at 81.3168% coverage. Best ByT5-small
12-epoch 5e-5 generated-gloss results are test exact 9.9043% / 10.1294% and CER
26.8289% / 26.6803% for seeds 123 / 42; its output is generated text, not motion.
Its training and inference entry points are `scripts/training/train_trivis_byt5_v4.py` and
`scripts/inference/predict_trivis_byt5_v4.py`.
ByT5 5e-5 six-epoch seed 123 selected validation CER 27.7154%; seed 42
replicated at 27.6163%. After validation selection, test exact scores were
8.1598% and 8.1035%, with test CER 28.4394% and 28.2570%.
The held-out test is far below the 70% exact target, and text-to-motion is not
implemented by these text-to-gloss models. A validation-only beam sweep on the
seed-123 5e-5 checkpoint found beam 1 exact 11.6122% / CER 27.7772%, beam 2
exact 9.2446% / CER 27.7154%, and beam 4 exact 8.4555% / CER 27.3832%.
Selection by CER therefore trades away exact-match rate; this sweep did not
revisit the test set. Inference entry-point smoke test passed.
On the 12-epoch checkpoint, validation greedy decoding is better on both exact
accuracy (12.8523%) and CER (26.3377%) than beam 2 or 4; seed 42 replicates this
(greedy exact 13.2469%, CER 26.4536%). Validation-selected beam-1 test exact
accuracy is 12.8869% / 13.2245%, with CER 26.5252% / 26.7376% for seeds 123 /
42. The same test set was evaluated under beam 2 earlier; neither test result
was used for selection.
Pinned multilingual mT5-small (revision
`73fb5dbe4756edadc8fbe8c769b0a109493acf7a`), seed 123, six epochs at 5e-5,
greedy decoding: validation exact accuracy 3.5513%, CER 38.7405%, and
pipe-delimited segment error 70.0708%. No source/target truncation or unknown
tokens occurred in train or validation. The result is substantially worse than
the ByT5 validation incumbent, so test was not evaluated. A 12-epoch
validation-only follow-up improved to exact accuracy 6.8207%, CER 31.6450%, and
pipe-delimited segment error 61.1693% at epoch 11; this still trails ByT5 greedy
validation (12.8523% exact, CER 26.3377%), so test remains untouched. A
validation-only mT5 beam sweep selected beam 4 by CER (exact 6.2570%, CER
30.5840%); beam 1 yields exact 6.8207%, CER 31.6450%. It remains uncompetitive
and test remains untouched.
The controlled 12-epoch ByT5/mT5 comparison used the same v4 split, seed 123,
prompt, LR, and effective batch size. ByT5 took 5,525.07 s total (460.4 s/epoch
average) and achieved greedy validation exact 12.8523%, CER 26.3377%. mT5 took
3,820.88 s total (318.4 s/epoch) and remained worse even after validation beam
selection (exact 6.2570%, CER 30.5840%). Historical reports lack per-epoch
timings, GPU utilization, and peak VRAM, so these will not be fabricated or
collected via repeated training.

The historical 70.4138% retrieval score is from v3 and not transcript-disjoint.
On the corrected v4 clean validation split (1,774 transcripts), the comparable
character-TF-IDF retrieval result is 0.1392% exact at 81.0034% coverage and
0.1127% exact across all examples. The v3 number is not comparable and does not
show that the transcript-disjoint target was reached.
The original 70.4138% v3 score was not transcript-disjoint. Motion output remains
retrieval plus labeled interpolation; no generative gloss-to-pose checkpoint or
validated motion-quality evaluation exists.

## Final model designation

- Best VieSign RGB candidate: existing RGB + Pose TCN ensemble because no new candidate exceeded its validation score.
- Best VieSign skeleton candidate: existing Pose TCN ensemble remains stronger on the VieSign benchmark than the new MediaPipe/DWPose alternatives.
- Best multimodal candidate: existing 60/40 RGB-probability/Pose-probability ensemble, test Top-1 39.5652%, Macro-F1 35.4845%.
- Temperature-calibrated weighted-logit fusion was selected on validation (Top-1 50.7279%, Macro-F1 46.1150%) but fell to 32.8261% / 29.2951% on frozen test; do not promote it. Reports: `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion.json` and `calibrated_fusion_test.json`.
- One spatially augmented uniform Pose TCN was rejected after validation fell to 22.6204% / 18.2003%; no frozen-test run.
- Best independent cross-dataset skeleton candidate: DWPose 54-joint hand+body TCN on signer-disjoint Multi-VSL.
- Best realtime-compatible model: DWPose 54-joint hand+body TCN.
- Best continuous recognition model: dilated residual TriViS CTC v4 with
  validation-selected prefix beam, test GER 80.1021%, exact sequence accuracy
  0.8044% at 49.5931% coverage; still not suitable for deployment.
- Best text-to-gloss model: ByT5-small 12-epoch, 5e-5 at 9.9043% / 10.1294%
  test exact accuracy for seeds 123 / 42; still far below target and not
  suitable for deployment.
- Best motion-generation model: none; available outputs use retrieved motion and
  interpolation.

## Reproduction

```bash
python3 -m scripts.training.train_r2plus1d_viesign --seed 42 --epochs 20 --batch-size 4 --lr 3e-4 --patience 5
python3 -m scripts.training.train_pose_temporal_transformer --seed 123 --architecture transformer --epochs 50 --patience 10 --batch-size 64
python3 -m scripts.training.train_stgcn_v2_research --seed 123 --epochs 60 --patience 10 --batch-size 64
python3 -m scripts.training.train_multimodal_research --seed 123
python3 -m scripts.training.train_rgb_crossdataset_research --seed 42 --epochs 30 --patience 8 --batch-size 64
python3 -m scripts.training.train_dwpose_tcn_research --seed 42 --epochs 50 --patience 8 --batch-size 64
python3 -m scripts.training.train_dwpose_tcn_research --seed 123 --epochs 50 --patience 8 --batch-size 64
python3 -m scripts.training.train_dwpose_tcn_research --seed 42 --epochs 50 --patience 8 --batch-size 64 --test
python3 -m scripts.evaluation.research_benchmark_dwpose
```
