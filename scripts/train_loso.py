#!/usr/bin/env python3
"""Train one subject-held-out fold with a separate validation subject."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from mambopro import CFG, MAMBOProV4, count_trainable_params, seed_everything
from mambopro.data import STAGE_NAMES, SleepSequenceDataset, load_sleepedf_subjects
from mambopro.training import FocalLoss, compute_class_weights, evaluate, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-subject", type=int, required=True)
    parser.add_argument("--validation-subject", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--mne-data-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=CFG.MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=CFG.PATIENCE)
    parser.add_argument("--workers", type=int, default=CFG.NUM_WORKERS)
    parser.add_argument("--device", type=str, default=CFG.DEVICE)
    return parser.parse_args()


def validate_subject_ids(test_subject: int, validation_subject: int) -> None:
    valid_ids = set(range(20))
    if test_subject not in valid_ids or validation_subject not in valid_ids:
        raise ValueError("Sleep-EDF-20 subject IDs must be between 0 and 19.")
    if test_subject == validation_subject:
        raise ValueError("Test and validation subjects must be different.")


def loader_for(dataset, batch_size: int, shuffle: bool, workers: int, device: str):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=workers > 0,
        drop_last=shuffle,
    )


def serializable_metrics(metrics: dict) -> dict:
    """Remove arrays and convert NumPy scalars for JSON output."""
    return {
        "loss": float(metrics["loss"]),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "kappa": float(metrics["kappa"]),
        "per_class_f1": [float(value) for value in metrics["per_class_f1"]],
    }


def main() -> None:
    args = parse_args()
    validation_subject = (
        args.validation_subject
        if args.validation_subject is not None
        else (args.test_subject + 1) % 20
    )
    validate_subject_ids(args.test_subject, validation_subject)

    if args.cache_dir:
        CFG.CACHE_DIR = args.cache_dir
    if args.mne_data_dir:
        CFG.MNE_DATA_DIR = args.mne_data_dir
    CFG.MAX_EPOCHS = args.epochs
    CFG.PATIENCE = args.patience
    CFG.NUM_WORKERS = args.workers
    CFG.ensure_dirs()
    seed_everything(CFG.SEED)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_subjects = load_sleepedf_subjects(range(20), cfg=CFG, cache_dir=CFG.CACHE_DIR)
    by_id = {subject.subject_id: subject for subject in all_subjects}
    train_subjects = [
        subject
        for subject in all_subjects
        if subject.subject_id not in {args.test_subject, validation_subject}
    ]
    validation_subjects = [by_id[validation_subject]]
    test_subjects = [by_id[args.test_subject]]

    train_dataset = SleepSequenceDataset(train_subjects, CFG.SEQ_LEN, augment=True)
    validation_dataset = SleepSequenceDataset(
        validation_subjects,
        CFG.SEQ_LEN,
        augment=False,
    )
    test_dataset = SleepSequenceDataset(test_subjects, CFG.SEQ_LEN, augment=False)

    train_loader = loader_for(
        train_dataset,
        CFG.BATCH_TRAIN,
        True,
        CFG.NUM_WORKERS,
        args.device,
    )
    validation_loader = loader_for(
        validation_dataset,
        CFG.BATCH_VAL,
        False,
        CFG.NUM_WORKERS,
        args.device,
    )
    test_loader = loader_for(
        test_dataset,
        CFG.BATCH_VAL,
        False,
        CFG.NUM_WORKERS,
        args.device,
    )

    class_weights = compute_class_weights(
        train_dataset.get_all_labels(),
        n_classes=CFG.N_CLASSES,
        device=args.device,
    )
    model = MAMBOProV4(CFG).to(args.device)
    criterion = FocalLoss(gamma=CFG.FOCAL_GAMMA, weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.LR,
        weight_decay=CFG.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CFG.MAX_EPOCHS,
        eta_min=1e-6,
    )
    amp_enabled = CFG.USE_AMP and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_validation_loss = float("inf")
    best_validation_f1 = -1.0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history = []
    start_time = time.time()

    print(
        f"train={len(train_subjects)} subjects, "
        f"validation={validation_subject}, test={args.test_subject}"
    )
    print(f"parameters={count_trainable_params(model):,}")

    for epoch in range(1, CFG.MAX_EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            args.device,
            grad_clip=CFG.GRAD_CLIP,
            scaler=scaler,
        )
        validation_metrics = evaluate(
            model,
            validation_loader,
            criterion,
            args.device,
            use_amp=amp_enabled,
        )
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_accuracy": float(train_accuracy),
                "validation": serializable_metrics(validation_metrics),
            }
        )

        improved = (
            validation_metrics["macro_f1"] > best_validation_f1
            or (
                np.isclose(validation_metrics["macro_f1"], best_validation_f1)
                and validation_metrics["loss"] < best_validation_loss
            )
        )
        if improved:
            best_validation_f1 = float(validation_metrics["macro_f1"])
            best_validation_loss = float(validation_metrics["loss"])
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_mf1={validation_metrics['macro_f1']:.4f}"
        )
        if patience_counter >= CFG.PATIENCE:
            print(f"early_stop epoch={epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training completed without a valid checkpoint.")

    model.load_state_dict({name: tensor.to(args.device) for name, tensor in best_state.items()})
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        args.device,
        use_amp=amp_enabled,
    )
    test_confusion_matrix = confusion_matrix(
        test_metrics["labels"],
        test_metrics["predictions"],
        labels=list(range(CFG.N_CLASSES)),
    )

    checkpoint_path = output_dir / f"fold_{args.test_subject:02d}_best.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": asdict(CFG),
            "best_epoch": best_epoch,
            "test_subject": args.test_subject,
            "validation_subject": validation_subject,
        },
        checkpoint_path,
    )

    result = {
        "model": "MAMBOProV4",
        "protocol": "18 train subjects / 1 validation subject / 1 test subject",
        "test_subject": args.test_subject,
        "validation_subject": validation_subject,
        "train_subjects": [subject.subject_id for subject in train_subjects],
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_f1,
        "test": serializable_metrics(test_metrics),
        "test_confusion_matrix": test_confusion_matrix.tolist(),
        "stage_names": STAGE_NAMES,
        "elapsed_seconds": time.time() - start_time,
        "history": history,
    }
    result_path = output_dir / f"fold_{args.test_subject:02d}_results.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"test_accuracy={test_metrics['accuracy']:.4f}")
    print(f"test_macro_f1={test_metrics['macro_f1']:.4f}")
    print(f"test_kappa={test_metrics['kappa']:.4f}")
    print(f"checkpoint={checkpoint_path}")
    print(f"results={result_path}")


if __name__ == "__main__":
    main()
