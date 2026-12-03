#!/usr/bin/env python3
"""
Multimodal RGB + Skeleton Fusion model for Vietnamese Sign Language (VSL).

Uses:
  - RGB stream: TransferVSLClassifier (ResNet-50 + 2-layer BiGRU + Temporal Attention)
    -> 512-d temporal context representation.
  - Skeleton stream: SkeletonBiLSTM (MediaPipe Holistic 75x3 -> 2-layer BiLSTM)
    -> 256-d temporal mean-pooled representation.
  - Fusion: Projection to shared 256-d space + Cross-Modal Self-Attention +
    Gated Residual Fusion + Classifier head.
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from scripts.training.train_sign_recognition_model import TransferVSLClassifier
from src.models.skeleton.baselines import SkeletonBiLSTM


def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


class CrossModalFusionVSL(nn.Module):
    """End-to-end RGB + Skeleton Cross-Modal Fusion Classifier."""

    def __init__(
        self,
        num_classes: int = 420,
        rgb_checkpoint: Optional[Path] = None,
        skel_checkpoint: Optional[Path] = None,
        rgb_hidden_dim: int = 256,
        skel_hidden_dim: int = 128,
        fusion_dim: int = 256,
        dropout: float = 0.3,
        freeze_backbones: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.rgb_dim = rgb_hidden_dim * 2  # 512
        self.skel_dim = skel_hidden_dim * 2  # 256
        self.fusion_dim = fusion_dim

        # 1. RGB Stream
        self.rgb_backbone = TransferVSLClassifier(
            num_classes=num_classes,
            hidden_dim=rgb_hidden_dim,
            dropout=0.3,
            backbone="resnet50",
            freeze_backbone=True,
        )
        if rgb_checkpoint is not None and Path(rgb_checkpoint).exists():
            ckpt_rgb = torch.load(rgb_checkpoint, map_location="cpu", weights_only=False)
            state_rgb = ckpt_rgb.get("model_state_dict", ckpt_rgb)
            state_rgb = {k: v.float() for k, v in state_rgb.items()}
            self.rgb_backbone.load_state_dict(state_rgb, strict=True)

        # 2. Skeleton Stream
        self.skel_backbone = SkeletonBiLSTM(
            input_dim=75 * 3,
            num_classes=num_classes,
            hidden_dim=skel_hidden_dim,
        )
        if skel_checkpoint is not None and Path(skel_checkpoint).exists():
            ckpt_skel = torch.load(skel_checkpoint, map_location="cpu", weights_only=False)
            state_skel = ckpt_skel.get("model_state_dict", ckpt_skel)
            state_skel = _strip_prefix(state_skel, "core.")
            state_skel = {k: v.float() for k, v in state_skel.items()}
            self.skel_backbone.load_state_dict(state_skel, strict=True)

        if freeze_backbones:
            for p in self.rgb_backbone.parameters():
                p.requires_grad = False
            for p in self.skel_backbone.parameters():
                p.requires_grad = False

        # 3. Modality Projections
        self.rgb_proj = nn.Sequential(
            nn.Linear(self.rgb_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.skel_proj = nn.Sequential(
            nn.Linear(self.skel_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 4. Cross-Modal Attention over the 2 modality tokens [RGB, Skel]
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(fusion_dim)

        # 5. Gated Multimodal Unit
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Sigmoid(),
        )

        # 6. Fusion Classifier Head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(fusion_dim, num_classes),
        )

    @torch.no_grad()
    def extract_rgb_context(self, rgb_frames: torch.Tensor) -> torch.Tensor:
        """Extract 512-d temporal attention context from RGB frames [B, T, 3, H, W]."""
        b, t, c, h, w = rgb_frames.shape
        x_frames = rgb_frames.view(b * t, c, h, w)
        feats = self.rgb_backbone.forward_features(x_frames).view(b, t, -1)
        gru_out, _ = self.rgb_backbone.temporal_gru(feats)
        context = self.rgb_backbone.attention(gru_out)
        return context

    @torch.no_grad()
    def extract_skel_context(self, skeleton_seq: torch.Tensor) -> torch.Tensor:
        """Extract 256-d mean-pooled BiLSTM context from skeleton [B, T, 75, 3]."""
        b, t, j, c = skeleton_seq.shape
        x = skeleton_seq.view(b, t, j * c)
        h = torch.relu(self.skel_backbone.proj(x))
        out, _ = self.skel_backbone.lstm(h)
        return out.mean(dim=1)

    def forward_from_features(self, rgb_feat: torch.Tensor, skel_feat: torch.Tensor) -> torch.Tensor:
        """Forward pass from pre-extracted [B, 512] RGB and [B, 256] Skeleton features."""
        r = self.rgb_proj(rgb_feat)      # [B, D]
        s = self.skel_proj(skel_feat)    # [B, D]

        tokens = torch.stack([r, s], dim=1)  # [B, 2, D]
        attn_out, _ = self.cross_attn(tokens, tokens, tokens)
        tokens = self.attn_norm(tokens + attn_out)
        r_att, s_att = tokens[:, 0], tokens[:, 1]

        g = self.gate(torch.cat([r_att, s_att], dim=-1))
        gated = g * r_att + (1.0 - g) * s_att
        combined = torch.cat([gated, r_att + s_att], dim=-1)  # [B, 2*D]
        return self.classifier(combined)

    def forward(self, rgb_frames: torch.Tensor, skeleton_seq: torch.Tensor) -> torch.Tensor:
        """End-to-end forward pass from raw video frames [B, T_rgb, 3, H, W] and skeleton [B, T_skel, 75, 3]."""
        rgb_feat = self.extract_rgb_context(rgb_frames)
        skel_feat = self.extract_skel_context(skeleton_seq)
        return self.forward_from_features(rgb_feat, skel_feat)
