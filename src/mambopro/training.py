"""Training and evaluation utilities for MAMBOPro v4."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from .config import CFG


class FocalLoss(nn.Module):
    """Multiclass focal loss."""

    def __init__(self, gamma: float = 1.0, weight=None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = functional.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
        )
        probability = torch.exp(-cross_entropy)
        focal = ((1.0 - probability) ** self.gamma) * cross_entropy
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def compute_class_weights(
    labels: Sequence[int],
    n_classes: int = CFG.N_CLASSES,
    device: str = CFG.DEVICE,
) -> torch.Tensor:
    """Compute square-root inverse-frequency weights with an N1 cap."""
    if len(labels) == 0:
        raise ValueError("Cannot compute class weights from an empty label sequence.")

    counts = Counter(labels)
    weights = []
    for class_index in range(n_classes):
        frequency = counts.get(class_index, 1) / len(labels)
        weights.append(1.0 / np.sqrt(frequency * n_classes))

    tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    tensor = tensor / tensor.sum() * n_classes
    if n_classes >= 3 and tensor[1] > tensor[2] * 2.0:
        tensor = tensor.clone()
        tensor[1] = tensor[2] * 2.0
    return tensor


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer,
    criterion,
    device: str,
    grad_clip: float = CFG.GRAD_CLIP,
    scaler=None,
) -> tuple[float, float]:
    """Train the model for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = (
        scaler is not None
        and scaler.is_enabled()
        and device.startswith("cuda")
    )

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            logits = model(x)
            loss = criterion(logits, y)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion,
    device: str,
    use_amp: bool = True,
) -> dict:
    """Evaluate a model and return scalar metrics and predictions."""
    model.eval()
    total_loss = 0.0
    predictions = []
    labels = []
    amp_enabled = use_amp and device.startswith("cuda")

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        labels.extend(y.cpu().tolist())

    if not labels:
        raise ValueError("Evaluation loader produced no samples.")

    predictions_array = np.asarray(predictions, dtype=np.int64)
    labels_array = np.asarray(labels, dtype=np.int64)
    return {
        "loss": total_loss / len(labels_array),
        "accuracy": accuracy_score(labels_array, predictions_array),
        "macro_f1": f1_score(
            labels_array,
            predictions_array,
            average="macro",
            zero_division=0,
        ),
        "kappa": cohen_kappa_score(labels_array, predictions_array),
        "per_class_f1": f1_score(
            labels_array,
            predictions_array,
            labels=list(range(CFG.N_CLASSES)),
            average=None,
            zero_division=0,
        ),
        "predictions": predictions_array,
        "labels": labels_array,
    }
