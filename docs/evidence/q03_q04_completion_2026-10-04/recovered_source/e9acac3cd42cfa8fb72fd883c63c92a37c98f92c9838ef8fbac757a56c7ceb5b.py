"""Normalization / activation building blocks shared by several components."""
import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """Channel-first LayerNorm: normalizes over the channel dim of a
    [batch, channels, time] tensor (torch's built-in LayerNorm normalizes
    over the last dim, so channels get transposed there and back)."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class LeakyReLUActivation(nn.Module):
    """Vanilla HiFi-GAN/VITS activation (no Snake at all), matching the
    signature of SnakeBeta so it can be used as a drop-in `activation_cls`
    -- this is what plain Piper/EdgeTTS's `use_snake=False` path uses
    instead of the Snake variant.
    """

    _SLOPE = 0.1

    def __init__(self, channels: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x, self._SLOPE)


class SnakeBeta(nn.Module):
    """Snake-Beta activation (later BigVGAN revision): x + (1/beta) *
    sin(alpha * x)^2, with alpha (frequency) and beta (amplitude) as two
    *separate* learnable parameters instead of Snake1d's single alpha
    reused for both roles. Both are stored and updated in log-space
    (matching BigVGAN's own released configs, e.g. bigvgan_base_24khz),
    which keeps them positive and stabilizes training instead of the raw
    parameter potentially crossing zero.

    Not present in EdgeTTS (which uses plain Snake1d) -- this is a
    BanhmiTTS-only addition, opt-in via `use_snake`.
    """

    def __init__(self, channels: int):
        super().__init__()
        # TEMPORARY EXPERIMENT (2026-08-26): swapped to EdgeTTS's linear-
        # space abs()+clamp() reparameterization (piper_train/vits/modules.py)
        # instead of this file's own log-space exp() one, to test whether
        # the reparameterization difference explains a measured UTMOS gap.
        # Revert to log_alpha/log_beta + exp() after the test.
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))
        self.beta = nn.Parameter(torch.ones(1, channels, 1))
        self._eps = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.abs().clamp(min=self._eps)
        beta = self.beta.abs().clamp(min=self._eps)
        return x + (1.0 / beta) * torch.sin(alpha * x) ** 2
