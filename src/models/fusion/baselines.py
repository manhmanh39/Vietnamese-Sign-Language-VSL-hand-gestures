"""Modular RGB + Skeleton Fusion baselines (E5: Late Fusion, E6: Feature Fusion)."""

import torch
import torch.nn as nn


class LateFusionModel(nn.Module):
    def __init__(self, rgb_model: nn.Module, skel_model: nn.Module, alpha: float = 0.5):
        super().__init__()
        self.rgb_model = rgb_model
        self.skel_model = skel_model
        self.alpha = alpha

    def forward(self, rgb: torch.Tensor, skel: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.rgb_model(rgb) + (1.0 - self.alpha) * self.skel_model(skel)


class FeatureFusionModel(nn.Module):
    def __init__(self, rgb_dim: int, skel_dim: int, num_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(rgb_dim + skel_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, rgb_feat: torch.Tensor, skel_feat: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([rgb_feat, skel_feat], dim=-1))
