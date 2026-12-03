# Text-to-Sign v3 Research Report - 2026-12-01

> **Validity correction:** The v3 split is not transcript-disjoint: its split key
> includes both normalized transcript and group, allowing identical transcripts
> to appear across splits. Therefore the 70.4138% test exact score and 99.8164%
> coverage below are historical retrieval metrics and do not support unseen-
> transcript generalization. See the corrected v4 results in
> [AUTONOMOUS_VSL_FINAL_REPORT.md](./AUTONOMOUS_VSL_FINAL_REPORT.md) and the v4
> reports under `research_reports/`.

## Dataset Alignment

TriViS is a sentence-level Vietnamese-to-gloss-to-pose source.

- 84453 usable rows
- 11900 normalized transcripts
- 11925 normalized gloss sequences
- 12638 normalized gloss tokens
- 46 normalized transcripts have conflicting gloss variants
- 58815 train, 12564 validation, 13074 test rows
- Four groups and three views: front/left/right
- Frame duration median 192 frames

The alignment is reliable for retrieval, but conflicts and repeated variants show that automatic exact sequence accuracy is sensitive to normalization and annotation variance.

## Translation Baselines

Validation char nearest-neighbor:

- Exact sequence accuracy: 70.6065%
- Set precision: 76.2730%
- Set recall: 75.6564%
- Mean gloss count error: 0.508118

Validation word nearest-neighbor:

- Exact sequence accuracy: 57.9752%
- Set precision: 64.3383%
- Set recall: 63.6806%

Char nearest-neighbor is the stronger baseline.

Validation threshold sweep selected 0.55 as the frozen threshold because it preserved 99.6896% coverage and strong sequence accuracy. Frozen test:

- Coverage: 99.8164%
- Supported samples: 13050/13074
- Exact sequence accuracy: 70.4138%
- Set precision: 76.6038%
- Set recall: 76.0092%
- Mean gloss count error: 0.483908

The test result is measured once after validation threshold selection.

## Motion Planning

The v3 motion index contains:

- 12638 indexed glosses
- 131049 indexed source entries
- Pose key, transcript, group, view, scene, fps, duration and shard provenance

The planner:

- Resolves front-view candidates first
- Rejects unsupported glosses
- Preserves one real pose source for each gloss
- Labels output segments as retrieved real pose
- Uses 6-frame cross-fade interpolation between retrieved clips

Interpolation is distinct from retrieved motion and is not presented as newly generated signing.

## Continuous Avatar Rendering

The example sequence is `tôi | lớp | 12 | học`.

- 4 real pose segments
- 24 frames per segment
- 6-frame cross-fade transitions
- 96 output frames
- 3.2 seconds at 30 fps
- 808845 bytes
- 32/32 output frames decoded in verification

Output:

- `research_outputs/text_to_sign/continuous_v3.mp4`

## Unsupported Input

The planner rejects sequences containing an unavailable gloss. It does not fabricate a sign or silently substitute unrelated motion.

## Scripts and Manifests

- Frozen split: `adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv`
- Conflicting variants: `adapters/trivis_sequence/v3/conflicting_transcript_variants.json`
- Motion index: `adapters/trivis_sequence/v3/gloss_motion_index.json`
- Baseline report: `research_reports/text_to_sign_v3/text_to_gloss_v3_baselines.json`
- Motion planner: `scripts/inference/trivis_motion_planner_v3.py`
- Continuous renderer: `scripts/inference/trivis_continuous_renderer_v3.py`
- Example MP4: `research_outputs/text_to_sign/continuous_v3.mp4`
