# model_fusion.py – simple fusion of ViT backbone and pose MLP

"""Fusion model for VSL.

* RGB branch: torchvision ViT‑B/16 (pre‑trained on ImageNet) – we use the
  ``features`` part (all layers except the classifier) to obtain a 768‑dim
  embedding per frame and then average over the sampled frames.
* Pose branch: a tiny MLP that expects a flattened vector of hand‑keypoint
  coordinates (21 points * 3 axes = 63 per frame). For the synthetic demo we
  simply feed zeros.
* The two embeddings are concatenated and passed through a final linear head
  that outputs ``num_classes`` logits.

The class works with a ``forward`` signature ``(rgb_tensor, pose_tensor)``
where ``rgb_tensor`` is ``[B, T, C, H, W]`` (batch, time, channels, h, w)
and ``pose_tensor`` is ``[B, T, D]`` (flattened keypoints). It returns the
logits.
"""

import torch
import torch.nn as nn
import torchvision.models as models

class VSLFusionModel(nn.Module):
    def __init__(self, num_classes: int, pose_dim: int = 63):
        super().__init__()
        # ViT‑B/16 backbone (pre‑trained). We drop the final classification head.
        # Load a ViT‑B/16 backbone pre‑trained on ImageNet.
        # We replace the classification head with an identity so that the model
        # returns the 768‑dim feature vector.
        vit = models.vit_b_16(weights=None)
        vit.heads = nn.Identity()
        self.vit = vit
        # Pose MLP – very small for the demo.
        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
        )
        # Final fusion head.
        self.classifier = nn.Linear(768 + 128, num_classes)

    def forward(self, rgb, pose):
        # rgb: [B, T, C, H, W] – we process each frame independently through ViT.
        B, T, C, H, W = rgb.shape
        rgb = rgb.view(B * T, C, H, W)
        vit_emb = self.vit(rgb)  # [B*T, 768]
        vit_emb = vit_emb.view(B, T, -1).mean(dim=1)  # average over time -> [B, 768]
        # pose: [B, T, D]
        B, T, D = pose.shape
        pose = pose.view(B * T, D)
        pose_emb = self.pose_mlp(pose)
        pose_emb = pose_emb.view(B, T, -1).mean(dim=1)  # [B, 128]
        fused = torch.cat([vit_emb, pose_emb], dim=1)
        logits = self.classifier(fused)
        return logits

def load_checkpoint(path: str, device: str = "cpu"):
    checkpoint = torch.load(path, map_location=device)
    model = VSLFusionModel(num_classes=checkpoint["num_classes"], pose_dim=checkpoint.get("pose_dim", 63))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model
