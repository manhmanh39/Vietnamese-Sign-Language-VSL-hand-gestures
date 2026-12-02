# Vietnamese Sign Language (VSL) inference demo

This repository packages an inference-only research demo for 420 isolated Vietnamese signs. It provides three browser demos from one local Flask server:

- **Video to text:** upload an isolated-sign clip for a gloss prediction, confidence, Top-5, and heuristic Vietnamese rendering.
- **Text to sign:** concatenate licensed VieSign-10K clips, or draw a skeleton avatar, for the glosses available locally.
- **Webcam:** capture browser frames and run the same local recognizer.

This is research software, not a translation or interpretation service. Continuous-sign decoding is a sliding-window heuristic and has not been evaluated as CSLR.

## Fresh install

```bash
git clone https://github.com/manhmanh39/Vietnamese-Sign-Language-VSL-hand-gestures.git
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
| `checkpoints_skeleton/stgcn_dg_best_spatial_seed42_best.pt` | 2.5 MiB | fallback spatial-DG pose recognizer |
| `research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed{42,123}_best.pt` | 7.0 MiB each | default two-model pose TCN ensemble |
| `assets/linguistics/{lexicon,grammar_rules}.json` | 872 KiB combined | Vietnamese grammar rendering |
| `assets/labels/class_to_idx.json` | 12 KiB | class-label reference |

No videos, pose caches, manifests, raw datasets, reports, or training outputs are included. The 67 MiB TriViS motion index is also excluded because its entries depend on excluded source media.

## Optional data for Text-to-Sign clips and avatar motion

Video-to-Text and Webcam work immediately after the fresh install. Text-to-Sign requires the source dataset and generated local manifests/pose files; these are intentionally separate because of size and data rights.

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

Open <http://127.0.0.1:8000> and use the **Video to Text**, **Text to Sign**, and **Webcam / Video Replay** tabs. The webcam panel accepts a local MP4/WebM replay file, so streaming inference can be tried without a physical webcam. For command-line checks in a second terminal:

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

Use `"mode":"avatar"` for skeleton rendering; it also needs the locally generated pose files. The service explicitly returns `no_match` when a requested term has no locally available clip.

## Docker

```bash
docker build -t vsl-inference-demo .
docker run --rm --gpus all -p 8000:8000 vsl-inference-demo
```

Docker builds receive the LFS-resolved checkpoint files only when the repository was cloned with `git lfs pull` first.

## Limitations

- Recognition is limited to the checkpoint's 420 isolated-sign classes.
- Text-to-Sign concatenates real clips; it is not a generative avatar or sentence-level signing model.
- Webcam and replay behavior have not been benchmarked on every browser/camera combination.
- No credentials, datasets, local environments, caches, or generated demo videos are part of this release.
