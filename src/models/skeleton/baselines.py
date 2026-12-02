"""Modular Skeleton baselines for VSL (E3: BiLSTM, E4: ST-GCN-style)."""

import torch
import torch.nn as nn


class SkeletonBiLSTM(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = torch.relu(self.proj(x))
        out, _ = self.lstm(h)
        return self.head(out.mean(dim=1))


class SimpleSTGCN(nn.Module):
    """Lightweight spatial-temporal graph conv block over [B, T, J, C] keypoints."""

    def __init__(self, num_joints: int, in_channels: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.adj = nn.Parameter(torch.eye(num_joints))
        self.spatial = nn.Linear(in_channels, hidden_dim)
        self.temporal = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        b, t, j, c = x.shape
        norm_adj = torch.softmax(self.adj, dim=-1)
        xs = torch.einsum("ij,btjc->btic", norm_adj, x)
        xs = torch.relu(self.spatial(xs)).mean(dim=2)  # [B, T, H]
        xt = torch.relu(self.temporal(xs.transpose(1, 2))).mean(dim=2)  # [B, H]
        return self.head(xt)
