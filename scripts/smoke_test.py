#!/usr/bin/env python3
"""Run a synthetic forward and backward pass."""

from __future__ import annotations

import argparse

import torch

from mambopro import CFG, MAMBOProV4, count_trainable_params, seed_everything
from mambopro.training import FocalLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    seed_everything(CFG.SEED)
    model = MAMBOProV4(CFG).to(args.device)
    model.train()

    x = torch.randn(
        args.batch_size,
        CFG.SEQ_LEN,
        CFG.EPOCH_LEN,
        1,
        device=args.device,
    )
    y = torch.randint(0, CFG.N_CLASSES, (args.batch_size,), device=args.device)
    logits = model(x)
    loss = FocalLoss(gamma=CFG.FOCAL_GAMMA)(logits, y)
    loss.backward()

    expected_parameters = 2_306_981
    parameter_count = count_trainable_params(model)
    if logits.shape != (args.batch_size, CFG.N_CLASSES):
        raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if parameter_count != expected_parameters:
        raise AssertionError(
            f"Expected {expected_parameters:,} parameters, found {parameter_count:,}."
        )
    if not torch.isfinite(loss):
        raise AssertionError("Loss is not finite.")

    print(f"device={args.device}")
    print(f"parameters={parameter_count}")
    print(f"logits_shape={tuple(logits.shape)}")
    print(f"loss={loss.item():.6f}")
    print("MAMBOPro v4 smoke test passed.")


if __name__ == "__main__":
    main()
