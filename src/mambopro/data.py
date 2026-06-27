"""Sleep-EDF-20 preprocessing and sequence datasets."""

from __future__ import annotations

import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mne
import numpy as np
import torch
from mne.datasets.sleep_physionet import age
from torch.utils.data import Dataset

from .config import CFG

STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]
PREPROCESSING_VERSION = "mambopro-v4-2026-06"


@dataclass
class SubjectData:
    """Processed data from one Sleep-EDF subject."""

    subject_id: int
    cache_path: str
    epochs: np.ndarray
    labels: np.ndarray


def set_mne_data_dir(path: str | os.PathLike[str]) -> None:
    """Route MNE downloads to the configured project directory."""
    resolved = str(Path(path).expanduser().resolve())
    Path(resolved).mkdir(parents=True, exist_ok=True)
    mne.set_config("MNE_DATA", resolved, set_env=True)
    mne.set_config("MNE_DATASETS_SLEEP_PHYSIONET_PATH", resolved, set_env=True)


def _load_cached_subject(subject_id: int, cache_path: str) -> SubjectData | None:
    """Load a non-empty subject cache."""
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) <= 1000:
        return None

    data = torch.load(cache_path, weights_only=False)
    epochs = np.asarray(data["epochs"], dtype=np.float32)
    labels = np.asarray(data["labels"], dtype=np.int64)
    if epochs.ndim != 2 or epochs.shape[0] != labels.shape[0]:
        raise ValueError(f"Invalid cache structure: {cache_path}")
    return SubjectData(subject_id, cache_path, epochs, labels)


def _select_fpz_cz(raw: mne.io.BaseRaw) -> str:
    """Select the canonical Fpz-Cz channel and reject silent substitutions."""
    for channel in raw.ch_names:
        normalized = channel.lower().replace("eeg", "").replace(" ", "")
        if "fpz-cz" in normalized:
            return channel
    raise ValueError(f"Fpz-Cz channel not found. Available channels: {raw.ch_names}")


def process_one_subject(
    subject_id: int,
    cfg=CFG,
    cache_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> SubjectData:
    """Download, preprocess, and cache one Sleep-EDF-20 subject."""
    cfg.resolve_paths()
    selected_cache_dir = Path(cache_dir or cfg.CACHE_DIR).expanduser().resolve()
    selected_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = selected_cache_dir / f"subj_{subject_id:02d}_mambopro_v4.pt"

    if not force:
        cached = _load_cached_subject(subject_id, str(cache_path))
        if cached is not None:
            return cached

    try:
        files = age.fetch_data(subjects=[subject_id], recording=[1], verbose=False)
    except TypeError:
        files = age.fetch_data(subjects=[subject_id], recordings=[1], verbose=False)

    raw = mne.io.read_raw_edf(files[0][0], preload=True, verbose="ERROR")
    annotations = mne.read_annotations(files[0][1])
    raw.set_annotations(annotations, emit_warning=False)
    raw.filter(0.3, 35.0, fir_design="firwin", verbose="ERROR")

    events, _ = mne.events_from_annotations(
        raw,
        event_id=STAGE_MAP,
        chunk_duration=30.0,
        verbose=False,
    )
    channel = _select_fpz_cz(raw)
    mne_epochs = mne.Epochs(
        raw,
        events,
        event_id=STAGE_MAP,
        tmin=0,
        tmax=30.0 - 1.0 / cfg.FS,
        baseline=None,
        preload=True,
        verbose="ERROR",
        picks=[channel],
    )

    data = mne_epochs.get_data()
    if data.ndim == 3:
        data = data[:, 0, :]

    if data.shape[1] > cfg.EPOCH_LEN:
        data = data[:, : cfg.EPOCH_LEN]
    elif data.shape[1] < cfg.EPOCH_LEN:
        padding = np.zeros((data.shape[0], cfg.EPOCH_LEN - data.shape[1]))
        data = np.concatenate([data, padding], axis=1)

    labels = events[: len(data), 2]
    sleep_indices = np.where(labels != 0)[0]
    if len(sleep_indices) > 0:
        start = max(0, sleep_indices[0] - cfg.WAKE_CROP)
        end = min(len(labels), sleep_indices[-1] + cfg.WAKE_CROP + 1)
        data = data[start:end]
        labels = labels[start:end]

    mean = float(np.mean(data))
    standard_deviation = float(np.std(data))
    data = (data - mean) / (standard_deviation + 1e-8)
    epochs_array = data.astype(np.float32)
    labels_array = labels.astype(np.int64)

    torch.save(
        {
            "epochs": epochs_array,
            "labels": labels_array,
            "subject_id": subject_id,
            "channel": channel,
            "preprocessing_version": PREPROCESSING_VERSION,
        },
        cache_path,
    )
    return SubjectData(subject_id, str(cache_path), epochs_array, labels_array)


def load_sleepedf_subjects(
    subject_ids: Iterable[int] | None = None,
    cfg=CFG,
    cache_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> list[SubjectData]:
    """Load or prepare a collection of Sleep-EDF-20 subjects."""
    cfg.resolve_paths()
    selected_ids = list(subject_ids if subject_ids is not None else range(20))
    set_mne_data_dir(cfg.MNE_DATA_DIR)
    return [
        process_one_subject(
            subject_id=subject_id,
            cfg=cfg,
            cache_dir=cache_dir,
            force=force,
        )
        for subject_id in selected_ids
    ]


def summarize_subjects(subjects: list[SubjectData]) -> dict:
    """Summarize subject, epoch, and class counts."""
    if not subjects:
        return {"n_subjects": 0, "n_epochs": 0, "counts": {}, "shares": {}}
    all_labels = np.concatenate([subject.labels for subject in subjects])
    counts = Counter(all_labels.tolist())
    total = len(all_labels)
    return {
        "n_subjects": len(subjects),
        "n_epochs": total,
        "counts": {STAGE_NAMES[index]: int(counts.get(index, 0)) for index in range(5)},
        "shares": {
            STAGE_NAMES[index]: float(counts.get(index, 0) / total) for index in range(5)
        },
    }


class SleepSequenceDataset(Dataset):
    """Sliding 15-epoch windows labeled by their center epoch."""

    def __init__(
        self,
        subject_data: list[SubjectData],
        sequence_length: int = CFG.SEQ_LEN,
        augment: bool = False,
    ):
        self.sequence_length = sequence_length
        self.augment = augment
        self.subject_data = subject_data
        self.samples: list[tuple[int, int]] = []

        for subject_index, subject in enumerate(subject_data):
            for start in range(len(subject.labels) - sequence_length + 1):
                self.samples.append((subject_index, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        subject_index, start = self.samples[index]
        subject = self.subject_data[subject_index]
        stop = start + self.sequence_length
        center = self.sequence_length // 2

        x = torch.from_numpy(subject.epochs[start:stop].copy()).float()
        y = int(subject.labels[start + center])

        if self.augment:
            if random.random() < 0.5:
                x = x + torch.randn_like(x) * 0.1
            if random.random() < 0.3:
                maximum_shift = int(CFG.EPOCH_LEN * 0.1)
                shift = random.randint(-maximum_shift, maximum_shift)
                x = torch.roll(x, shifts=shift, dims=-1)

        return x.unsqueeze(-1), torch.tensor(y, dtype=torch.long)

    def get_all_labels(self) -> list[int]:
        """Return center labels in dataset order."""
        center = self.sequence_length // 2
        return [
            int(self.subject_data[subject_index].labels[start + center])
            for subject_index, start in self.samples
        ]
