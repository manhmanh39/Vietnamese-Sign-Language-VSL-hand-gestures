"""Modular RGB baselines for VSL ISLR (E1: CNN+Pooling, E2: CNN+BiLSTM)."""

import torch
import torch.nn as nn
import torchvision.models as models


class CNNTemporalPooling(nn.Module):
    def __init__(self, num_classes: int, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(models, backbone)(weights=weights)
        in_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.encoder = net
        self.head = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        feat = self.encoder(x.view(b * t, c, h, w)).view(b, t, -1)
        pooled = feat.mean(dim=1)
        return self.head(pooled)


class CNNBiLSTM(nn.Module):
    def __init__(self, num_classes: int, backbone: str = "resnet18", hidden_dim: int = 256, pretrained: bool = True):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(models, backbone)(weights=weights)
        in_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.encoder = net
        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.head = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        feat = self.encoder(x.view(b * t, c, h, w)).view(b, t, -1)
        out, _ = self.lstm(feat)
        return self.head(out.mean(dim=1))
