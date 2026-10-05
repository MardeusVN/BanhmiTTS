# Combines convnext.py + heads.py (both adapted from warisqr007/vocos,
# CC0-1.0) -- see their docstrings for what's ported vs. scoped out.
"""VocosStreamingGenerator: same VocosBackbone + ISTFTHead pairing as
`Vocos/generator.py`, but every conv and the final reconstruction are
causal (see convnext.py/heads.py) instead of the non-causal "same"-padded
originals. Input is `initial_channel`, fed the VITS latent `z_slice`, same
convention as `Vocos/generator.py` and `BigVGan/generator.py` -- not
upstream's mel-spectrogram input.

Same default dim/intermediate_dim/num_layers/n_fft/hop_length as
Vocos/generator.py (this fork didn't change them), so any params/speed
delta measured against plain VocosGenerator isolates the cost of going
causal, holding capacity fixed.
"""
import torch
from torch import nn

from .convnext import VocosBackbone
from .heads import ISTFTHead


class VocosStreamingGenerator(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        n_fft: int = 1024,
        hop_length: int = 256,
        dim: int = 512,
        intermediate_dim: int = 1536,
        num_layers: int = 8,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.backbone = VocosBackbone(
            input_channels=initial_channel,
            dim=dim,
            intermediate_dim=intermediate_dim,
            num_layers=num_layers,
            gin_channels=gin_channels,
        )
        self.head = ISTFTHead(dim=dim, n_fft=n_fft, hop_length=hop_length)

    def forward(self, x: torch.Tensor, g=None) -> torch.Tensor:
        x = self.backbone(x, g=g)  # [B, T, dim], channel-last
        return self.head(x)  # [B, 1, T_wav]

    def remove_weight_norm(self):
        # No weight_norm anywhere in this architecture -- kept for
        # interface parity with the other Generator classes.
        pass
