#!/usr/bin/env python3
"""Verify the published aggregate metrics using only the standard library."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "results" / "original_v4_summary.json"
MATRIX_PATH = ROOT / "results" / "confusion_matrix.csv"


def load_matrix() -> list[list[int]]:
    with MATRIX_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    return [[int(value) for value in row[1:]] for row in rows[1:]]


def compute_metrics(matrix: list[list[int]]) -> dict:
    n_classes = len(matrix)
    row_totals = [sum(row) for row in matrix]
    column_totals = [
        sum(matrix[row][column] for row in range(n_classes))
        for column in range(n_classes)
    ]
    total = sum(row_totals)
    true_positives = [matrix[index][index] for index in range(n_classes)]
    accuracy = sum(true_positives) / total

    precision = [
        true_positives[index] / column_totals[index] for index in range(n_classes)
    ]
    recall = [true_positives[index] / row_totals[index] for index in range(n_classes)]
    f1 = [
        2.0 * precision[index] * recall[index] / (precision[index] + recall[index])
        for index in range(n_classes)
    ]
    expected_agreement = (
        sum(row_totals[index] * column_totals[index] for index in range(n_classes))
        / total**2
    )
    kappa = (accuracy - expected_agreement) / (1.0 - expected_agreement)
    return {
        "n": total,
        "accuracy": accuracy,
        "macro_f1": sum(f1) / n_classes,
        "cohen_kappa": kappa,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def assert_close(name: str, observed: float, expected: float, tolerance: float = 1e-12):
    if abs(observed - expected) > tolerance:
        raise AssertionError(f"{name}: observed={observed}, expected={expected}")


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = compute_metrics(load_matrix())
    assert metrics["n"] == summary["n_center_epoch_predictions"]
    assert_close("accuracy", metrics["accuracy"], summary["pooled"]["accuracy"])
    assert_close("macro_f1", metrics["macro_f1"], summary["pooled"]["macro_f1"])
    assert_close("cohen_kappa", metrics["cohen_kappa"], summary["pooled"]["cohen_kappa"])
    for metric_name in ("precision", "recall", "f1"):
        for index, observed in enumerate(metrics[metric_name]):
            assert_close(
                f"{metric_name}[{index}]",
                observed,
                summary[metric_name][index],
            )
    print("Result snapshot verified.")
    print(
        f"n={metrics['n']} accuracy={metrics['accuracy']:.6f} "
        f"macro_f1={metrics['macro_f1']:.6f} "
        f"kappa={metrics['cohen_kappa']:.6f}"
    )


if __name__ == "__main__":
    main()
