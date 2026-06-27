"""MAMBOPro v4 model definition."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import CFG, disable_torch_compile_for_mamba

disable_torch_compile_for_mamba()

try:
    from mamba_ssm import Mamba2
except Exception as exc:  # pragma: no cover - depends on a CUDA/Linux runtime
    Mamba2 = None
    _MAMBA_IMPORT_ERROR = exc
else:
    _MAMBA_IMPORT_ERROR = None


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _ = x.shape
        weights = self.pool(x).view(batch_size, channels)
        weights = self.fc(weights).view(batch_size, channels, 1)
        return x * weights


class ResidualConvBlock(nn.Module):
    """Two convolution layers with batch normalization and a residual path."""

    def __init__(self, channels: int, kernel_size: int, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.block(x)
        minimum_length = min(x.shape[2], output.shape[2])
        return self.activation(x[:, :, :minimum_length] + output[:, :, :minimum_length])


class BiMamba(nn.Module):
    """Bidirectional Mamba-2 with independent forward and reverse parameters."""

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int, head_dim: int):
        super().__init__()
        if Mamba2 is None:
            raise ImportError(
                "mamba_ssm.Mamba2 is required. Install the CUDA dependencies "
                "from requirements-cuda.txt with --no-build-isolation."
            ) from _MAMBA_IMPORT_ERROR

        kwargs = {
            "d_model": d_model,
            "d_state": d_state,
            "d_conv": d_conv,
            "expand": expand,
            "headdim": head_dim,
        }
        self.forward_mamba = Mamba2(**kwargs)
        self.backward_mamba = Mamba2(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        forward_output = self.forward_mamba(x)
        backward_output = self.backward_mamba(x.flip(dims=[1])).flip(dims=[1])
        return (forward_output + backward_output) * 0.5


class MaxAvgPool1d(nn.Module):
    """Blend adaptive maximum and average pooling."""

    def __init__(self, output_size: int, alpha: float = 0.5):
        super().__init__()
        self.average_pool = nn.AdaptiveAvgPool1d(output_size)
        self.maximum_pool = nn.AdaptiveMaxPool1d(output_size)
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.maximum_pool(x) + (1.0 - self.alpha) * self.average_pool(x)


class BiMambaBlock(nn.Module):
    """Pre-normalization residual bidirectional Mamba-2 block."""

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        head_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.normalization = nn.LayerNorm(d_model)
        self.bimamba = BiMamba(d_model, d_state, d_conv, expand, head_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.bimamba(self.normalization(x)))


class MAMBOProV4(nn.Module):
    """Production v4 architecture."""

    def __init__(self, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        self.sequence_length = cfg.SEQ_LEN
        self.model_dimension = cfg.D_MODEL
        half_dimension = cfg.D_MODEL // 2

        self.spindle_stream = nn.Sequential(
            nn.Conv1d(1, half_dimension, kernel_size=50, padding=25),
            nn.BatchNorm1d(half_dimension),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT * 0.5),
            ResidualConvBlock(half_dimension, kernel_size=25, dropout=cfg.DROPOUT * 0.5),
            ResidualConvBlock(half_dimension, kernel_size=15, dropout=cfg.DROPOUT * 0.5),
        )
        self.delta_stream = nn.Sequential(
            nn.Conv1d(1, half_dimension, kernel_size=400, padding=200),
            nn.BatchNorm1d(half_dimension),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT * 0.5),
            ResidualConvBlock(half_dimension, kernel_size=100, dropout=cfg.DROPOUT * 0.5),
            ResidualConvBlock(half_dimension, kernel_size=50, dropout=cfg.DROPOUT * 0.5),
        )

        self.subepoch_pool = MaxAvgPool1d(output_size=6, alpha=0.5)
        self.channel_attention = SEBlock(cfg.D_MODEL, reduction=8)
        self.input_normalization = nn.LayerNorm(cfg.D_MODEL)
        self.backbone = nn.Sequential(
            *[
                BiMambaBlock(
                    cfg.D_MODEL,
                    cfg.D_STATE,
                    cfg.D_CONV,
                    cfg.EXPAND,
                    cfg.HEADDIM,
                    cfg.DROPOUT,
                )
                for _ in range(cfg.N_MAMBA_LAYERS)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.D_MODEL),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(cfg.D_MODEL, cfg.N_CLASSES),
        )

    def _encode_epochs(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, sequence, 3000, 1]`` into Mamba tokens."""
        batch_size, sequence_length, samples, channels = x.shape
        if sequence_length != self.sequence_length:
            raise ValueError(
                f"Expected {self.sequence_length} epochs, received {sequence_length}."
            )
        if channels != 1:
            raise ValueError(f"Expected one EEG channel, received {channels}.")

        x = x.reshape(batch_size * sequence_length, samples, channels).permute(0, 2, 1)
        spindle = self.spindle_stream(x)
        delta = self.delta_stream(x)
        minimum_length = min(spindle.shape[2], delta.shape[2])
        features = torch.cat(
            [spindle[:, :, :minimum_length], delta[:, :, :minimum_length]],
            dim=1,
        )

        features = self.subepoch_pool(features)
        features = self.channel_attention(features)
        features = features.permute(0, 2, 1)
        return features.reshape(
            batch_size,
            sequence_length * 6,
            self.model_dimension,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.input_normalization(self._encode_epochs(x))
        output = self.backbone(tokens)
        center_start = (self.sequence_length // 2) * 6
        center_tokens = output[:, center_start : center_start + 6, :]
        return self.head(center_tokens.mean(dim=1))


MAMBOPro_v4 = MAMBOProV4


def count_trainable_params(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_model(cfg=CFG, device: str | None = None) -> MAMBOProV4:
    """Construct MAMBOPro v4 on the selected device."""
    selected_device = device or cfg.DEVICE
    return MAMBOProV4(cfg).to(selected_device)
