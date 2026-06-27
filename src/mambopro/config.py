"""Configuration for MAMBOPro v4."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class MamboConfig:
    """Canonical v4 model, data, and training configuration."""

    USE_AMP: bool = True
    AMP_DTYPE: torch.dtype = torch.bfloat16

    DATASET: str = "SleepEDF-20"
    FS: int = 100
    EPOCH_SEC: int = 30
    WAKE_CROP: int = 60
    SEQ_LEN: int = 15

    D_MODEL: int = 128
    D_STATE: int = 64
    D_CONV: int = 4
    EXPAND: int = 2
    HEADDIM: int = 16
    DROPOUT: float = 0.15
    N_MAMBA_LAYERS: int = 3
    N_CLASSES: int = 5

    BATCH_TRAIN: int = 128
    BATCH_VAL: int = 256
    MAX_EPOCHS: int = 40
    LR: float = 3e-4
    WEIGHT_DECAY: float = 1e-2
    GRAD_CLIP: float = 1.0
    PATIENCE: int = 15
    FOCAL_GAMMA: float = 1.0
    NUM_WORKERS: int = 2
    SEED: int = 42

    USE_HMM: bool = False

    PROJECT_DIR: str | None = None
    CACHE_DIR: str | None = None
    MODEL_DIR: str | None = None
    RESULT_DIR: str | None = None
    MNE_DATA_DIR: str | None = None

    @property
    def EPOCH_LEN(self) -> int:
        return self.FS * self.EPOCH_SEC

    @property
    def DEVICE(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    def resolve_paths(self) -> "MamboConfig":
        """Populate local paths without mounting external storage."""
        if self.PROJECT_DIR is None:
            default_root = Path.cwd() / ".mambopro"
            self.PROJECT_DIR = os.environ.get("MAMBOPRO_HOME", str(default_root))

        root = Path(self.PROJECT_DIR).expanduser().resolve()
        self.PROJECT_DIR = str(root)
        self.CACHE_DIR = self.CACHE_DIR or str(root / "data")
        self.MODEL_DIR = self.MODEL_DIR or str(root / "checkpoints")
        self.RESULT_DIR = self.RESULT_DIR or str(root / "results")
        self.MNE_DATA_DIR = self.MNE_DATA_DIR or str(root / "mne_data")
        return self

    def ensure_dirs(self) -> None:
        """Create data and output directories."""
        self.resolve_paths()
        for path in (self.CACHE_DIR, self.MODEL_DIR, self.RESULT_DIR, self.MNE_DATA_DIR):
            if path is not None:
                Path(path).mkdir(parents=True, exist_ok=True)


CFG = MamboConfig().resolve_paths()


def seed_everything(seed: int = CFG.SEED) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def disable_torch_compile_for_mamba() -> None:
    """Disable Torch Dynamo for compatibility with Mamba CUDA kernels."""
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    try:
        import torch._dynamo

        torch._dynamo.disable()
    except Exception:
        pass
