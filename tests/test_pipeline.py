"""Automated tests for VSL research pipeline (Phase 10)."""

from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn

from src.datasets.prepare_pools import norm_gloss, verify_no_leakage
from src.models.rgb.baselines import CNNTemporalPooling, CNNBiLSTM
from src.models.skeleton.baselines import SkeletonBiLSTM, SimpleSTGCN
from src.models.fusion.baselines import LateFusionModel, FeatureFusionModel

ROOT = Path(__file__).resolve().parent.parent


def test_label_normalization():
    assert norm_gloss("  XIN_CHÀO  ") == "xin chào"
    assert norm_gloss("Buổi__Sáng") == "buổi sáng"


def test_islr_manifest_no_leakage():
    p = ROOT / "data/processed/islr_manifest.csv"
    assert p.exists(), "islr_manifest.csv must exist"
    df = pd.read_csv(p)
    assert len(df) > 0
    stats = verify_no_leakage(df, "ISLR")
    assert stats["leakage_free"] is True


def test_rgb_models_forward_and_loss():
    x = torch.randn(2, 4, 3, 64, 64)
    y = torch.tensor([0, 1])
    for cls in (CNNTemporalPooling, CNNBiLSTM):
        m = cls(num_classes=5, backbone="resnet18", pretrained=False)
        out = m(x)
        assert out.shape == (2, 5)
        loss = nn.CrossEntropyLoss()(out, y)
        loss.backward()


def test_skeleton_models_forward_and_loss():
    x_seq = torch.randn(2, 16, 42)
    m_lstm = SkeletonBiLSTM(input_dim=42, num_classes=5)
    out1 = m_lstm(x_seq)
    assert out1.shape == (2, 5)

    x_graph = torch.randn(2, 16, 21, 3)
    m_stgcn = SimpleSTGCN(num_joints=21, in_channels=3, num_classes=5)
    out2 = m_stgcn(x_graph)
    assert out2.shape == (2, 5)


def test_fusion_models_forward():
    rgb = CNNTemporalPooling(num_classes=5, backbone="resnet18", pretrained=False)
    skel = SkeletonBiLSTM(input_dim=42, num_classes=5)
    late = LateFusionModel(rgb, skel)
    out_late = late(torch.randn(2, 4, 3, 64, 64), torch.randn(2, 16, 42))
    assert out_late.shape == (2, 5)

    feat = FeatureFusionModel(rgb_dim=128, skel_dim=64, num_classes=5)
    out_feat = feat(torch.randn(2, 128), torch.randn(2, 64))
    assert out_feat.shape == (2, 5)
