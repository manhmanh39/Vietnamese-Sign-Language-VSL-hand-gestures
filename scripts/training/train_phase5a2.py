#!/usr/bin/env python3
"""
scripts/training/train_phase5a2.py
Phase 5A.2: Controlled combination of Spatial DG + Class Balancing on AnatomicalSTGCN_v2.
Configs:
  A  : Spatial DG + Balanced Softmax (ls=0.0)
  B  : Spatial DG + Class-balanced Sampler (ls=0.0, no double balancing)
  C1 : Spatial DG + Balanced Softmax + Label Smoothing 0.03
  C2 : Spatial DG + Balanced Softmax + Label Smoothing 0.05
Selects top-2 configs strictly by validation (0.5*val_top1 + 0.5*val_macro_f1),
then runs 3 seeds (42, 123, 2024) for each of the top-2 configs.
"""

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize
from scripts.training.train_phase5a_imbalance import gpu_spatial_augment

SKEL_MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
CKPT_DIR = ROOT / "checkpoints_phase5a2"
REPORTS_DIR = ROOT / "reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def run_config(
    name: str,
    use_sampler: bool,
    use_bal_softmax: bool,
    label_smoothing: float,
    seed: int,
    X_tr: torch.Tensor, y_tr: torch.Tensor,
    X_va: torch.Tensor, y_va: torch.Tensor,
    X_te: torch.Tensor, y_te: torch.Tensor,
    train_class_counts: np.ndarray,
    tr_counts_dict: Dict[int, int],
    device: torch.device,
    epochs: int = 60,
) -> Dict:
    assert not (use_sampler and use_bal_softmax), "Avoid double balancing!"
    torch.manual_seed(seed)
    np.random.seed(seed)

    if use_sampler:
        w = np.array([1.0 / max(1, train_class_counts[int(y)]) for y in y_tr.numpy()], dtype=np.float64)
        sampler = WeightedRandomSampler(w, num_samples=len(y_tr), replacement=True)
        tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, sampler=sampler)
    else:
        tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    model = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Prior computed strictly on train split
    log_prior = torch.log(torch.tensor(np.maximum(train_class_counts, 1), dtype=torch.float32, device=device))

    best_score, best_va_top1, best_va_f1, best_ep = -1.0, 0.0, 0.0, 0
    ckpt_path = CKPT_DIR / f"phase5a2_{name}_seed{seed}_best.pt"
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = gpu_spatial_augment(xb.to(device)), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            if use_bal_softmax:
                loss = F.cross_entropy(logits + log_prior.unsqueeze(0), yb, label_smoothing=label_smoothing)
            else:
                loss = F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va.to(device)).argmax(1).cpu().numpy()
        va_top1 = float((va_preds == y_va.numpy()).mean())
        _, _, va_f1, _ = precision_recall_fscore_support(y_va.numpy(), va_preds, average="macro", zero_division=0)
        score = 0.5 * va_top1 + 0.5 * float(va_f1)
        if score > best_score:
            best_score = score
            best_va_top1 = va_top1
            best_va_f1 = float(va_f1)
            best_ep = ep
            torch.save({
                "epoch": ep, "config": name, "seed": seed,
                "use_sampler": use_sampler, "use_bal_softmax": use_bal_softmax,
                "label_smoothing": label_smoothing,
                "model_state_dict": model.state_dict(),
                "val_top1": va_top1, "val_macro_f1": float(va_f1),
            }, ckpt_path)

    train_sec = round(time.time() - t0, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    with torch.no_grad():
        te_logits = model(X_te.to(device)).cpu()
    probs = F.softmax(te_logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    y_np = y_te.numpy()
    top1 = float((preds == y_np).mean())
    top3 = float(np.mean([y_np[i] in np.argsort(probs[i])[-3:] for i in range(len(y_np))]))
    top5 = float(np.mean([y_np[i] in np.argsort(probs[i])[-5:] for i in range(len(y_np))]))
    _, _, f1, _ = precision_recall_fscore_support(y_np, preds, average="macro", zero_division=0)

    rare_mask = np.array([tr_counts_dict.get(int(c), 0) <= 5 for c in y_np])
    rare_acc = float((preds[rare_mask] == y_np[rare_mask]).mean())
    freq_acc = float((preds[~rare_mask] == y_np[~rare_mask]).mean())

    return {
        "config": name, "seed": seed, "best_epoch": best_ep,
        "val_top1": round(best_va_top1, 6), "val_macro_f1": round(best_va_f1, 6),
        "test_top1": round(top1, 6), "test_top3": round(top3, 6), "test_top5": round(top5, 6),
        "test_macro_f1": round(float(f1), 6),
        "rare_class_acc_le5": round(rare_acc, 4), "freq_class_acc_gt5": round(freq_acc, 4),
        "train_time_sec": train_sec, "checkpoint": str(ckpt_path),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(SKEL_MANIFEST)

    def load_split(sp):
        sub = df[df["split"] == sp].reset_index(drop=True)
        arr = np.stack([augment_and_normalize(np.load(ROOT / p)["keypoints"], seq_len=32, is_train=False, aug_mode="none") for p in sub["skeleton_path"]])
        return torch.from_numpy(arr), torch.tensor(sub["class_id"].astype(int).values, dtype=torch.long), sub

    X_tr, y_tr, tr_sub = load_split("train")
    X_va, y_va, _ = load_split("val")
    X_te, y_te, _ = load_split("test")

    vc = tr_sub["class_id"].value_counts()
    train_class_counts = np.array([vc.get(c, 1) for c in range(420)], dtype=np.int64)
    tr_counts_dict = vc.to_dict()

    configs = [
        ("A_bal_softmax", False, True, 0.0),
        ("B_sampler", True, False, 0.0),
        ("C1_bal_softmax_ls003", False, True, 0.03),
        ("C2_bal_softmax_ls005", False, True, 0.05),
    ]

    single_results = []
    for name, u_samp, u_bs, ls in configs:
        res = run_config(name, u_samp, u_bs, ls, 42, X_tr, y_tr, X_va, y_va, X_te, y_te, train_class_counts, tr_counts_dict, device)
        single_results.append(res)
        print(f"[{name}] val_top1={res['val_top1']:.4f} val_f1={res['val_macro_f1']:.4f} | test_top1={res['test_top1']:.4f} test_f1={res['test_macro_f1']:.4f} | rare={res['rare_class_acc_le5']:.4f} freq={res['freq_class_acc_gt5']:.4f}")

    # Select top-2 strictly by validation (0.5*val_top1 + 0.5*val_macro_f1)
    ranked = sorted(single_results, key=lambda x: 0.5 * x["val_top1"] + 0.5 * x["val_macro_f1"], reverse=True)
    top2_names = [ranked[0]["config"], ranked[1]["config"]]
    print(f"\n[Phase 5A.2] Top-2 configs by validation: {top2_names}. Running seeds 123 and 2024...")

    multi_seed = {}
    for name, u_samp, u_bs, ls in configs:
        if name not in top2_names:
            continue
        runs = [next(r for r in single_results if r["config"] == name)]
        for s in (123, 2024):
            runs.append(run_config(name, u_samp, u_bs, ls, s, X_tr, y_tr, X_va, y_va, X_te, y_te, train_class_counts, tr_counts_dict, device))
        multi_seed[name] = {
            "runs": runs,
            "mean_test_top1": round(float(np.mean([x["test_top1"] for x in runs])), 6),
            "std_test_top1": round(float(np.std([x["test_top1"] for x in runs])), 6),
            "mean_test_f1": round(float(np.mean([x["test_macro_f1"] for x in runs])), 6),
            "mean_rare_acc": round(float(np.mean([x["rare_class_acc_le5"] for x in runs])), 4),
        }

    out = {"single_seed_42": single_results, "top2_val_configs": top2_names, "multi_seed": multi_seed}
    (REPORTS_DIR / "phase5a2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
