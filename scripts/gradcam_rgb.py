#!/usr/bin/env python3
"""Create a Grad-CAM frame grid for the RGB ResNet-50 recognizer."""
import argparse
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import build, local_path, rgb_tensor
from scripts.training.train_sign_recognition_model import sample_video_frames


def gradcam_maps(activations, gradients, output_size=224):
    if activations.shape != gradients.shape or activations.ndim != 4:
        raise ValueError("Activations and gradients must have matching [T,C,H,W] shapes.")
    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    cams = torch.relu((channel_weights * activations).sum(dim=1, keepdim=True))
    cams = F.interpolate(cams, size=(output_size, output_size), mode="bilinear", align_corners=False)
    flat = cams.flatten(2)
    minima = flat.min(dim=2).values[:, :, None, None]
    maxima = flat.max(dim=2).values[:, :, None, None]
    return ((cams - minima) / (maxima - minima).clamp_min(1e-8)).squeeze(1)


def create_gradcam(model, frames, class_id=None):
    if model.backbone_name != "resnet50":
        raise ValueError("Grad-CAM currently supports the RGB ResNet-50 checkpoint.")
    captured = {}

    def capture_activations(_module, _inputs, output):
        captured["activations"] = output
        output.register_hook(lambda gradient: captured.__setitem__("gradients", gradient))

    target_layer = model.spatial_backbone[-2]
    handle = target_layer.register_forward_hook(capture_activations)
    try:
        model.zero_grad(set_to_none=True)
        frames = frames.detach().requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            logits = model(frames.unsqueeze(0))
            selected_class = int(logits[0].argmax()) if class_id is None else int(class_id)
            if not 0 <= selected_class < logits.shape[1]:
                raise ValueError(f"class_id must be in [0, {logits.shape[1] - 1}].")
            logits[0, selected_class].backward()
        cams = gradcam_maps(captured["activations"], captured["gradients"])
    finally:
        handle.remove()
    probabilities = torch.softmax(logits.detach(), dim=1)[0]
    return cams.detach().cpu().numpy(), selected_class, float(probabilities[selected_class])


def save_overlay_grid(frames, cams, output_path, class_id, confidence):
    if len(frames) != len(cams):
        raise ValueError("Frame and CAM counts do not match.")
    columns = 4
    rows = (len(frames) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3 * rows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= len(frames):
            continue
        heatmap = cv2.applyColorMap(np.uint8(np.clip(cams[index], 0, 1) * 255), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(frames[index], 0.55, heatmap, 0.45, 0)
        axis.imshow(overlay)
        axis.set_title(f"Frame {index + 1}")
    figure.suptitle(f"RGB Grad-CAM — class {class_id}, confidence {confidence:.3f}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints_combined_resnet50/sign_model_best.pt")
    parser.add_argument("--class-id", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "results/gradcam_rgb.png")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    video_path = local_path(args.video)
    checkpoint = local_path(args.checkpoint)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    model, _ = build("rgb", checkpoint, device)
    frames_tensor = rgb_tensor(video_path).to(device)
    cams, class_id, confidence = create_gradcam(model, frames_tensor, args.class_id)
    raw_frames = sample_video_frames(str(video_path), num_frames=16, frame_size=224, is_train=False)
    save_overlay_grid(raw_frames, cams, args.output, class_id, confidence)
    print(f"Grad-CAM saved to {args.output} (class={class_id}, confidence={confidence:.4f})")


if __name__ == "__main__":
    main()
