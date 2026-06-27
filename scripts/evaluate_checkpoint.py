#!/usr/bin/env python3
"""Evaluate a release-format checkpoint on one Sleep-EDF subject."""

from __future__ import annotations

import argparse
import json

import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from mambopro import CFG, MAMBOProV4
from mambopro.data import STAGE_NAMES, SleepSequenceDataset, load_sleepedf_subjects
from mambopro.training import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--mne-data-dir", default=None)
    parser.add_argument("--device", default=CFG.DEVICE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.subject not in range(20):
        raise ValueError("Sleep-EDF-20 subject IDs must be between 0 and 19.")
    if args.cache_dir:
        CFG.CACHE_DIR = args.cache_dir
    if args.mne_data_dir:
        CFG.MNE_DATA_DIR = args.mne_data_dir
    CFG.ensure_dirs()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("test_subject") != args.subject:
        raise ValueError(
            f"Checkpoint test subject is {checkpoint.get('test_subject')}, "
            f"but --subject is {args.subject}."
        )

    subject = load_sleepedf_subjects(
        [args.subject],
        cfg=CFG,
        cache_dir=CFG.CACHE_DIR,
    )
    dataset = SleepSequenceDataset(subject, CFG.SEQ_LEN, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=CFG.BATCH_VAL,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        pin_memory=args.device.startswith("cuda"),
    )

    model = MAMBOProV4(CFG).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = evaluate(
        model,
        loader,
        torch.nn.CrossEntropyLoss(),
        args.device,
        use_amp=CFG.USE_AMP,
    )
    matrix = confusion_matrix(
        metrics["labels"],
        metrics["predictions"],
        labels=list(range(CFG.N_CLASSES)),
    )
    output = {
        "subject": args.subject,
        "stage_names": STAGE_NAMES,
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "kappa": float(metrics["kappa"]),
        "per_class_f1": [float(value) for value in metrics["per_class_f1"]],
        "confusion_matrix": matrix.tolist(),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
