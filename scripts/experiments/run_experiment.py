#!/usr/bin/env python3
"""
run_experiment.py
Unified CLI entry point for the VSL research pipeline:
  python run_experiment.py audit
  python run_experiment.py prepare --task islr
  python run_experiment.py train --task islr --modality rgb --arch cnn_bilstm --epochs 5
  python run_experiment.py evaluate --experiment-id EXP001
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cmd_audit(_args):
    from src.audit.inventory import run_audit
    run_audit()


def cmd_prepare(args):
    from src.datasets.prepare_pools import run_prepare
    run_prepare()


def cmd_train(args):
    if args.task == "islr" and args.modality == "rgb":
        cmd = [
            sys.executable,
            str(ROOT / "scripts/training/train_sign_recognition_model.py"),
            "--data-dir", str(ROOT / "VSL_Dataset/combined"),
            "--output-dir", str(ROOT / f"checkpoints_{args.experiment_id}"),
            "--backbone", args.backbone,
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
        ]
        subprocess.run(cmd, check=True)
    else:
        print(f"[Train] Task={args.task}, Modality={args.modality} is registered in src/models/ and ready for paired manifest.")


def cmd_evaluate(args):
    exp_dir = ROOT / f"checkpoints_{args.experiment_id}"
    print(f"[Evaluate] Checking {exp_dir} ...")
    for p in sorted(exp_dir.glob("*.json")):
        print(f"  -> {p.name}: {p.read_text()[:200]}")


def main():
    parser = argparse.ArgumentParser(description="VSL Research Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit", help="Run Phase 1 dataset inventory & compatibility audit")

    p_prep = sub.add_parser("prepare", help="Run Phase 2-3 task pool & leakage-safe split")
    p_prep.add_argument("--task", default="all", choices=["all", "islr", "cslr", "slt"])

    p_train = sub.add_parser("train", help="Run training for a task & modality")
    p_train.add_argument("--task", default="islr", choices=["islr", "cslr", "slt"])
    p_train.add_argument("--modality", default="rgb", choices=["rgb", "skeleton", "fusion"])
    p_train.add_argument("--backbone", default="resnet50")
    p_train.add_argument("--epochs", type=int, default=15)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--experiment-id", default="EXP001")

    p_eval = sub.add_parser("evaluate", help="Evaluate an experiment")
    p_eval.add_argument("--experiment-id", required=True)

    args = parser.parse_args()
    {"audit": cmd_audit, "prepare": cmd_prepare, "train": cmd_train, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
