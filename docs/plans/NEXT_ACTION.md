# VSL Next Action

## Completed ByT5 seed-123 run

The first FP16 attempt produced NaN loss and was stopped before test evaluation.
FP32/BF16 diagnostics were finite; FP16 gradients were not. The corrected run
uses BF16 on RTX 3060 and selected by validation CER.

- Validation: exact accuracy 6.7080%, character error rate 30.7437%, gloss-token
  error rate 60.3764%.
- Test (one held-out evaluation): exact accuracy 6.1339%, character error rate
  30.9492%, gloss-token error rate 60.8401%, 1,777 examples.
- All source/target sequences fit within the configured maximum lengths.
- This improves validation CER versus the corrected character BiGRU baseline
  (33.4166%), but test exact accuracy is below its best seed (7.3720%).
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_bf16.json`
- Checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_bf16_best.pt`

## Completed seed-42 replication

- Validation: exact accuracy 6.3698%, character error rate 31.1583%, gloss-token
  error rate 60.8732%.
- Test (one held-out evaluation): exact accuracy 6.1339%, character error rate
  31.2254%, gloss-token error rate 61.3893%, 1,777 examples.
- Both seeds have the same rounded test exact accuracy (6.1339%); ByT5's test
  CER is lower than the corrected character model's, but exact accuracy is not.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_bf16.json`
- Checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_bf16_best.pt`

## Completed validation-only learning-rate comparison

- Seed 123, 5e-5: validation exact accuracy 9.2446%, character error rate
  27.7154%, gloss-segment error rate 55.3230%.
- No held-out test examples were evaluated.
- This improves validation CER versus the previous best (30.7437%).
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_validation.json`

## Completed seed-42 replication at 5e-5

- Validation: exact accuracy 9.0755%, character error rate 27.6163%, gloss
  segment error rate 55.4287%.
- Test: exact accuracy 8.1035%, character error rate 28.2570%, gloss segment
  error rate 56.4674% on 1,777 examples.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5.json`
- Checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5_best.pt`

## Completed frozen test evaluation of seed-123 5e-5 checkpoint

- Test: exact accuracy 8.1598%, CER 28.4394%, gloss-segment error rate 56.8659%
  on 1,777 examples; evaluated once after validation-only selection.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_test_evaluation.json`

Together with seed 42, the 5e-5 setting yields test exact accuracy 8.1035% and
8.1598%, CER 28.2570% and 28.4394%. Exact accuracy remains far below the target.

## Completed validation-only beam sweep

On seed-123, 5e-5 checkpoint:

- Beam 1 (greedy): exact 11.6122%, CER 27.7772%.
- Beam 2: exact 9.2446%, CER 27.7154%.
- Beam 4: exact 8.4555%, CER 27.3832%.
- Minimum-CER selection chooses beam 4, while exact accuracy favors greedy.
- Test was not evaluated again.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_validation_beam_sweep.json`
- Inference CLI smoke test passed on `Tôi muốn đi học.`; output:
  `tôi | đi học | muốn.` This output is not a quality evaluation.

## Completed longer fine-tuning, validation only

- Seed 123, 12-epoch schedule at 5e-5: validation exact accuracy 9.6392%,
  CER 26.3558%, gloss-segment error rate 53.4200% (best at epoch 11).
- No held-out test examples were evaluated.
- This improves CER versus the six-epoch 5e-5 run (27.7154%).
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_12ep_validation.json`
- Checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_lr5e5_12ep_validation_best.pt`

## Completed seed-42 12-epoch replication

- Validation: exact accuracy 9.0755%, CER 26.4884%, gloss-segment error rate
  53.7795%.
- Test: exact accuracy 10.1294%, CER 26.6803%, gloss-segment error rate 54.2811%
  on 1,777 examples.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5_12ep.json`
- Checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed42_lr5e5_12ep_best.pt`

## Completed frozen test evaluation of seed-123 12-epoch checkpoint

- Test: exact accuracy 9.9043%, CER 26.8289%, gloss-segment error rate 54.6904%
  on 1,777 examples; evaluated once after validation-only selection.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_12ep_test_evaluation.json`

Across seeds 123 / 42, 12-epoch 5e-5 test exact accuracy is 9.9043% / 10.1294%
and CER is 26.8289% / 26.6803%.

## Completed validation-only beam sweep on seed-123 12-epoch model

- Beam 1 (greedy): exact accuracy 12.8523%, CER 26.3377%.
- Beam 2: exact accuracy 9.6392%, CER 26.3558%.
- Beam 4: exact accuracy 9.5265%, CER 26.5425%.
- Greedy is best on both validation exact accuracy and CER.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_12ep_validation_beam_sweep.json`

## Completed validation-only beam sweep on seed-42 12-epoch model

- Beam 1 (greedy): exact accuracy 13.2469%, CER 26.4536%.
- Beam 2: exact accuracy 9.0755%, CER 26.4884%.
- Beam 4: exact accuracy 8.9628%, CER 26.5231%.
- Greedy is best on both validation exact accuracy and CER.
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed42_lr5e5_12ep_validation_beam_sweep.json`

## Completed validation-selected greedy test evaluation

Validation beam sweeps selected greedy decoding (beam 1) for both 12-epoch
checkpoints. Test results for this decoding configuration:

- Seed 123: exact sequence accuracy 12.8869%, CER 26.5252%, gloss-segment
  error rate 53.7103% (1,777 clean transcripts).
- Seed 42: exact sequence accuracy 13.2245%, CER 26.7376%, gloss-segment
  error rate 54.0334% (1,777 clean transcripts).
- Mean exact accuracy across these two seeds: 13.0557%; mean CER: 26.6314%.
- Validation, not test, selected beam 1. Earlier beam-2 test results remain
  separately reported; do not compare/select settings using these test results.
  The same held-out split has now been evaluated under two decoding settings.
- Reports:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed123_lr5e5_12ep_test_beam1.json`
  `research_reports/trivis_byt5_v4/trivis_byt5_small_seed42_lr5e5_12ep_test_beam1.json`

The target of 70% exact sequence accuracy remains unmet. ByT5's byte-level
representability is not semantic coverage, and these models generate gloss text,
not sign motion.

## Completed mT5-small validation-only comparison

mT5-small revision `73fb5dbe4756edadc8fbe8c769b0a109493acf7a`, seed 123,
5e-5 learning rate, six epochs, effective batch size 32, greedy decoding:

- Validation exact sequence accuracy 3.5513%, CER 38.7405%, and gloss-segment
  error rate 70.0708%.
- No train/validation source or target truncation; no unknown tokens in either
  split. This is not semantic coverage.
- Test was not evaluated because the result was not competitive with the
  validation-selected ByT5 12-epoch greedy model (12.8523% exact, CER 26.3377%).
- Checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_mt5_small_seed123_lr5e5_validation_best.pt`
- Report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_mt5_small_seed123_lr5e5_validation.json`

The 12-epoch follow-up reached best validation at epoch 11: exact sequence
accuracy 6.8207%, CER 31.6450%, and gloss-segment error 61.1693%. This improved
substantially over the six-epoch mT5 run but remains worse than ByT5 greedy
validation (12.8523% exact, CER 26.3377%). Neither mT5 run evaluated test.

- 12-epoch report:
  `research_reports/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_mt5_small_seed123_lr5e5_12ep_validation.json`
- 12-epoch checkpoint:
  `research_checkpoints/trivis_byt5_v4/trivis_byt5_small_transcript_disjoint_v4_mt5_small_seed123_lr5e5_12ep_validation_best.pt`

## Completed mT5 validation-only beam sweep

- Beam 1: exact 6.8207%, CER 31.6450%.
- Beam 2: exact 6.2570%, CER 30.8995%.
- Beam 4: exact 6.2570%, CER 30.5840% (minimum validation CER).
- The CER-selected mT5 setting remains far below ByT5's validation greedy
  result (exact 12.8523%, CER 26.3377%). Test was not evaluated.
- Report:
  `research_reports/trivis_byt5_v4/trivis_mt5_small_seed123_lr5e5_12ep_validation_beam_sweep.json`

## Compute-efficient ByT5/mT5 comparison — closed

The completed 12-epoch runs are the controlled comparison; no more ByT5/mT5
seeds, longer schedules, or minor tokenizer variants are planned.

- Both use the same transcript-disjoint TriViS v4 clean split (8,321 train,
  1,774 validation, 1,777 test), same prompt, effective batch size 32, LR
  5e-5, seed 123, and validation-only selection.
- ByT5 greedy validation: exact 12.8523%, CER 26.3377%; 12 epochs, 5,525.07 s
  total, approximately 460.4 s/epoch and 21.93 train+validation
  examples/second averaged across the run.
- mT5 greedy validation: exact 6.8207%, CER 31.6450%. Beam-4 validation
  selected by CER gives exact 6.2570%, CER 30.5840%; still materially behind
  ByT5. It trained 12 epochs in 3,820.88 s, approximately 318.4 s/epoch and
  31.70 train+validation examples/second.
- These are retrospective run averages, not per-epoch timings. The old reports
  did not capture per-epoch GPU utilization or peak VRAM; do not invent those
  values or rerun solely to collect them. Both reports include per-epoch loss
  and validation metrics.
- The historical 70.4138% retrieval number came from v3, which permits
  transcript overlap and is not comparable. On the exact same corrected v4
  clean validation set, character-TF-IDF retrieval obtains 0.1392% exact among
  81.0034% covered and 0.1127% exact across all 1,774 examples. Retrieval and
  generated-translation results are separately labeled; use these v4 values
  for protocol-matched comparison.
- Neither architecture's test set was used for this comparison. mT5 is
  discarded because it is substantially worse on validation, even though its
  observed run was faster.

The interrupted ByT5 18-epoch attempt is not resumed under the new policy. No
training process is active; its partial checkpoint is not a completed result.

## Completed CTC temporal-context experiment

One seed-123 dilated residual temporal model (dilations 1/2/4, 48-frame input)
was trained with the v4 transcript split, train-only gloss vocabulary, and
validation GER early stopping.

- Validation: GER 81.6110%, exact 0.4595%, 6,093 supported examples
  (48.4494% coverage), versus the incumbent 86.3192% / 0.1641%.
- Frozen test, evaluated once after validation selection: GER 81.5275%, exact
  0.6757%, 6,216 supported examples (49.5931% coverage), versus baseline test
  GER 86.1907%, exact 0.1448%. This is a meaningful but still weak improvement.
- 16 epochs, 297.14 s total (about 18.6 s/epoch); mean GPU utilization 92.94%,
  peak process-allocated VRAM 718.6 MiB, peak reserved VRAM 854 MiB. Per-epoch
  train loss, validation metrics, sample throughput, and GPU telemetry are
  recorded in the training report.
- Checkpoint:
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best.pt`
- Training report:
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123.json`
- One-time test report:
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best_test_evaluation.json`
- This is transcript-disjoint, not group/view-disjoint, and does not establish
  signer-independent continuous recognition.

## Completed main-video validation-calibration check (candidate rejected)

Temperature-calibrated weighted-logit fusion (fixed 60/40 RGB/Pose, scalar
temperatures fit on validation only) increased validation Top-1/Macro-F1 from
48.9362%/43.3486% to 50.7279%/46.1150%. Its one-time frozen-test result was
32.8261%/29.2951%, worse than the incumbent 39.5652%/35.4845%; do not promote
or tune from test. The validation and test signer sets are disjoint. This
reinforces that a validation gain alone does not solve held-out-signer
generalization.

- Validation report:
  `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion.json`
- One-time test report:
  `research_reports/uniform_pose_rgb_ensemble/calibrated_fusion_test.json`
- Implementation:
  `scripts/evaluation/evaluate_uniform_pose_rgb_calibrated_fusion.py`

## Completed CTC decoding and open-vocabulary checks

- On the full supported validation set, greedy dilated CTC achieved GER
  81.6144% / exact 0.4595%. Prefix beam width 8 with top-8 nonblank candidates
  and LM weight 0 improved this to 80.3307% / 0.6729%.
- A training-only smoothed bigram LM did not improve validation GER: weights
  0.15 / 0.30 gave 81.3523% / 83.2544%. Do not use the LM.
- Width16/top16 achieved 80.2702% GER, but only 0.0605 percentage points better
  than width8/top8 and took 53.40 s versus 44.89 s. Prefer width8/top8.
- One-time test evaluation of width8/top8: GER 80.1021%, exact 0.8044% on 6,216
  supported sequences (49.5931% coverage). Paired greedy re-evaluation on the
  same examples: 81.5241% / 0.6757%. This is a modest decoding gain, not
  deployment-ready recognition.
- Reports:
  `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam_validation.json`,
  `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam_test_once.json`,
  `research_reports/trivis_ctc_v4/dilated_tcn_v1_prefix_beam16_top16_validation.json`

A single character-level CTC run was stopped by validation early stopping after
five epochs (32.39 s). It increased validation support from 48.4494% to 83.4924%
but reached only 99.9558% GER and 0% exact sequence accuracy. No test inference
was run. Character targets have p95 minimum CTC length 59 frames, above the
existing 48-frame cache.

## Completed video checks (no promotion)

- Scalar-temperature RGB/Pose fusion was not promoted: validation improved but
  its one frozen-test result regressed below the incumbent.
- One spatially augmented uniform Pose TCN (rotation/scale/translation/noise)
  fell to validation Top-1 22.6204% / Macro-F1 18.2003%, versus unaugmented
  seed42 42.7772% / 38.2807%. No test run.
- A third training-only LOSO fold (signer2, 158 clips from the train split)
  reached 39.8734% Top-1 / 25.8585% Macro-F1; existing folds signer1/signer9
  reached 37.0370%/21.7904% and 25.0000%/14.1299%. These are diagnostic
  training-signers-only results, not estimates of the official test cohort.

## Completed 96-frame character CTC follow-up (candidate rejected)

The separate 96-frame cache finished with 169 shards and 84,453 rows. It did
not overwrite the original 48-frame cache:

```bash
python3 -m scripts.data.build_trivis_ctc_shard_cache \
  --target-frames 96 \
  --output-dir data/processed/trivis_ctc_shards_96f
```

The 96-frame character CTC validation run used:

```bash
python3 -m scripts.training.train_trivis_ctc_v4 \
  --architecture dilated_tcn_v1 --target-unit character --target-frames 96 \
  --cache-dir data/processed/trivis_ctc_shards_96f --seed 123 --epochs 16 \
  --patience 3 --min-delta 0.001 --batch-size 64 --learning-rate 5e-4 \
  --tag character_ctc_96f_v1_validation
```

- Support: 12,570 / 12,576 validation sequences (99.9523%); 12,570 rows were
  evaluable. The prior 48-frame character model supported 10,500 / 12,576
  (83.4924%).
- The selected checkpoint is epoch 1: GER 100.0137%, exact sequence accuracy
  0%. The lowest raw validation GER in the four logged epochs was 99.9468%
  at epoch 3, also with 0% exact accuracy. That 0.000669 absolute improvement
  over epoch 1 was below `--min-delta 0.001`, so it did not replace the
  selected checkpoint. The run early-stopped after four epochs / 50.37 s.
  No test inference was run.
- Peak process-allocated/reserved VRAM: 191.03 / 238 MiB; mean GPU utilization
  84.00%. Training report:
  `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_96f_v1_validation_seed123.json`
- Checkpoint:
  `research_checkpoints/trivis_ctc_v4/trivis_ctc_transcript_disjoint_character_ctc_96f_v1_validation_seed123_best.pt`

Higher temporal resolution repaired character-target sequence feasibility but
did not make character CTC learn gloss strings. Do not rerun this experiment.
Important checkpoint detail: the report's selected checkpoint is epoch 1
(GER 100.0137%). Epoch 3's raw GER 99.9468% did not meet `--min-delta 0.001`.
The trainer now saves every new raw GER best while using `min_delta` only for
early-stopping patience.

## Completed subword CTC follow-ups

The SentencePiece BPE tokenizer was trained only from train-split glosses and
has 512 pieces plus CTC blank and gloss separator. The tokenizer SHA256 is
`8748532be0fe8800e7fd77d8f99bff36a766e288833c6ff7f7be25a75afe9ef1`; both
frame-rate runs used the identical model.

- Seed 123, 96 frames, greedy: validation GER 86.1706%, exact 0.5487%,
  coverage 100%; selected epoch 14 (226.91 s, mean GPU utilization 86.03%,
  peak allocated/reserved 233.13 / 306 MiB).
- Seed 123, 96 frames, validation-selected acoustic 8/8 beam: GER 84.5545%,
  exact 0.6918%, full validation coverage 100%. On the exact 6,093-row
  gloss-baseline common-support subset, GER 79.1276%, exact 1.3950%, versus
  gloss CTC 8/8 GER 80.3307%, exact 0.6729%.
- Seed 42 replication, same 96-frame BPE config: greedy validation GER
  85.3929%, exact 0.5725%; 8/8 beam full GER 83.9713%, exact 0.7475%.
  On the common subset, beam GER 78.2068%, exact 1.5263%. No test inference.
- Controlled 48-frame BPE run with the identical tokenizer: support 99.4752%,
  greedy GER 89.2013%, exact 0.3357%. Stop 48-frame variations.
- One-time frozen-test inference for the selected seed-123 96-frame BPE
  checkpoint/8/8 beam: coverage 100%, GER 84.8288%, exact 0.3510%. Paired
  greedy: 86.3266% / 0.2553%. The prior gloss test result (GER 80.1021%,
  exact 0.8044%) covers only 49.5931%, so the aggregate test scores are not
  comparable on a common support. Do not run test again for seed 42, 48f, or
  decoder tuning. Preserve the gloss model as the partial-coverage low-GER
  option; BPE is the full-coverage candidate, not a proven overall test winner.

Reports:

- `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_96f_bpe512_v1_validation_seed123.json`
- `research_reports/trivis_ctc_v4/subword_ctc_96f_bpe512_v1_prefix_beam_common_validation.json`
- `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_96f_bpe512_v1_validation_seed42.json`
- `research_reports/trivis_ctc_v4/subword_ctc_96f_bpe512_v1_prefix_beam_validation_seed42.json`
- `research_reports/trivis_ctc_v4/trivis_ctc_transcript_disjoint_subword_ctc_48f_bpe512_v1_validation_seed123.json`
- `research_reports/trivis_ctc_v4/subword_ctc_96f_bpe512_v1_prefix_beam_test_once.json`

## Webcam restore and API preprocessing correction (2026-12-02)

- Runtime: project `venv`, Python 3.10.12, MediaPipe 0.10.11 with
  `mp.solutions`; the global/system Python is unchanged.
- The original API on port 8000 was not touched. The updated isolated API is
  on `127.0.0.1:8001`; health confirms the uniform-pose RGB ensemble and
  pose-only TCN routes are loaded.
- The webcam stream keeps a per-session MediaPipe tracker and reuses pose
  landmarks for overlapping frames. The browser captures at 10 fps and
  requests inference up to every 200 ms; confidence abstention, 2-vote
  smoothing, duplicate suppression, session reset, and latency display are
  implemented.
- No physical `/dev/video` device is available. The replay benchmark is not
  live-camera latency.
- A small 8-sample shared-preprocessing API smoke test passed, but its class-
  skewed results are only a route check and are not a model comparison.
- The first complete 893-clip API comparison finished without touching the
  frozen test. Its report is retained at
  `research_reports/webcam_model_comparison_validation_batch.json`. It used
  JPEG quality 75 after the RGB training sampler had already cropped/resized
  frames to 224x224, unlike the real webcam's raw-resolution input. Results
  (RGB 15.68% Top-1 / 11.36% Macro-F1; pose 28.00% / 27.77%; fused 33.37% /
  31.43%) are diagnostic only and must not drive model selection or calibration.
- On the same cached validation features/checkpoints, the recorded offline
  incumbent remains 48.9362% Top-1 / 43.3486% Macro-F1. A direct single-clip
  check confirmed JPEG-75 after resizing can change RGB top-1/confidence; the
  API path now submits raw-resolution RGB frames so the API itself performs the
  training-matched center crop/resize. Replay and browser JPEG quality are
  raised to 90.
- The diagnostic run wrote a validation calibration file, but the API on 8001
  has not been restarted and did not load it. Replace it only after the
  corrected full-validation run.
- Corrected raw-resolution JPEG-90 pilot on 96 random validation clips:
  API RGB 17.71% Top-1 / 10.57% Macro-F1; API pose 29.17% / 19.56%; fused
  33.33% / 21.56%. On those exact sample IDs, cached training features score
  RGB 20.83% / 12.99%, pose 48.96% / 33.31%, fused 51.04% / 34.82%.
- Re-extracting those same pose clips locally through the API's isolated
  MediaPipe path reproduces API pose predictions exactly (Top-1 agreement
  100%, probability MAE 0). Fresh per-clip pose features differ from the
  cached training features (normalized feature MAE 0.0305; top-1 agreement
  37.5%). A diagnostic run retaining one tracker across unrelated clips
  recovers cached-like pose/fusion accuracy, confirming the cache was produced
  with cross-clip MediaPipe state. Do not use that persistent-across-clips
  result for model selection; it leaks tracker state between independent
  recordings. The training extractor needs a per-video tracker reset and the
  pose checkpoint should be retrained on corrected train/validation features.
- The extractor now creates and closes a fresh Holistic tracker per video,
  writes to an optional isolated output directory, and preserves the historical
  cache by default; `--splits train val` avoids extracting held-out test data.
  The pose trainer now accepts explicit manifest/checkpoint/report directories
  so corrected features can be trained without overwriting
  existing checkpoints.
- Focused regression tests for tracker lifecycle, pose normalization, API route,
  streaming, model sampling, and paced replay pass (14 tests).
- The replay benchmark now simulates the browser's 10-FPS capture / 5-FPS
  single-flight inference cadence, advances sliding windows from a looping
  recorded-video source, and counts missed inference ticks and frames omitted
  between submitted windows. It explicitly does not model physical capture.
- The corrected full 893-clip validation comparison with tracker reset per
  clip is currently running to quantify the deployable incumbent, collect GPU
  telemetry, and fit calibration on the same input path. Pilot outputs:
  `research_reports/webcam_model_comparison_validation_q90_pilot.json` and
  `.samples.jsonl`.

Command currently running:

```bash
venv/bin/python -m scripts.evaluation.benchmark_webcam_models \
  --url http://127.0.0.1:8001/api/v1 \
  --models rgb pose spatial_dg \
  --jpeg-quality 90 --write-calibration \
  --gpu-utilization-log research_reports/webcam_model_comparison_validation_q90_gpu_monitor.csv \
  --output research_reports/webcam_model_comparison_validation_q90.json
```

If interrupted, let the current process stop before rerunning; cached per-sample
outputs resume from `research_reports/webcam_model_comparison_validation_q90.samples.jsonl`.
Do not use the test split.

Only after that full report is valid, restart port 8001 (never port 8000) to
load calibration. Then measure each streaming route; these are recorded-video
replay, not live-camera results:

```bash
venv/bin/python -m scripts.evaluation.benchmark_webcam_e2e --url http://127.0.0.1:8001/api/v1 --model rgb --stream --samples 80 --output research_reports/webcam_e2e_rgb_stream_replay.json
venv/bin/python -m scripts.evaluation.benchmark_webcam_e2e --url http://127.0.0.1:8001/api/v1 --model pose --stream --samples 80 --output research_reports/webcam_e2e_pose_stream_replay.json
venv/bin/python -m scripts.evaluation.benchmark_webcam_e2e --url http://127.0.0.1:8001/api/v1 --model spatial_dg --stream --samples 80 --output research_reports/webcam_e2e_rgb_pose_stream_replay.json
```

## Next signer-generalization experiment

The existing pose signer-GRL runs and naive spatial augmentation were weaker
than the incumbent; cross-dataset RGB temporal Transformers also remain below
the incumbent on validation. A compute-small, modality-specific pilot is now
implemented: attach a gradient-reversal signer head to the cached RGB temporal
Transformer features, use only verified VieSign train signers for the signer
loss, verify signer-disjoint validation, and early-stop on the validation
mean of Top-1 and Macro-F1. It records wall time, samples/second, sampled GPU
utilization, peak VRAM, and does not evaluate the frozen test.

Run this only after the webcam validation/replay measurements finish so there
is no GPU contention:

```bash
venv/bin/python -m scripts.training.train_rgb_signer_adversarial --seed 42 --strength 0.05 --epochs 30 --patience 7 --batch-size 64
```

Compare its validation metrics with the 39.5652% frozen-test Top-1 /
35.4845% Macro-F1 incumbent and the corrected full-validation RGB+pose report.
If the pilot does not materially improve validation Top-1 and Macro-F1, do not
expand to a strength/seed sweep; record the regression and choose the next
data-backed direction. Never tune or select on the frozen test.

Do not repeat CTC, ByT5/mT5, the rejected spatial-augmentation run, or prior
completed RGB/pose fusion variants.
