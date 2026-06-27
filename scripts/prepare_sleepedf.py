#!/usr/bin/env python3
"""Download and preprocess Sleep-EDF-20 subjects."""

from __future__ import annotations

import argparse
import json

from mambopro.config import CFG
from mambopro.data import load_sleepedf_subjects, summarize_subjects


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(range(20)),
        help="Sleep-EDF subject IDs to prepare.",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--mne-data-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cache_dir:
        CFG.CACHE_DIR = args.cache_dir
    if args.mne_data_dir:
        CFG.MNE_DATA_DIR = args.mne_data_dir
    CFG.ensure_dirs()

    subjects = load_sleepedf_subjects(
        subject_ids=args.subjects,
        cfg=CFG,
        cache_dir=CFG.CACHE_DIR,
        force=args.force,
    )
    print(json.dumps(summarize_subjects(subjects), indent=2))


if __name__ == "__main__":
    main()
