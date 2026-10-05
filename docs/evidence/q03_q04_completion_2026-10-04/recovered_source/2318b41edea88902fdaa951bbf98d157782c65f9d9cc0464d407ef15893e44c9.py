# Reconstructed from memory of gemelo-ai/vocos's `vocos/models.py`
# (Vocos class, mel-conditioned variant) -- see convnext.py's docstring for
# the confidence caveat.
"""VocosGenerator: VocosBackbone (ConvNeXt stack at frame rate) + ISTFTHead
(predicted STFT -> fixed inverse STFT). Input here is `initial_channel`,
fed the VITS latent `z_slice` exactly like `BigVGan/generator.py` and
`vits/modules/generator.py` -- not `vits.modules.generator.Generator`'s
family, which upsamples to sample rate with `ConvTranspose1d`. Vocos's
whole premise is that this network never needs to run above the input's
own frame rate at all.

Default dim/intermediate_dim/num_layers below follow my best recollection
of the released 24kHz mel-conditioned checkpoint's config (dim=512,
intermediate_dim=1536, num_layers=8, ~13.5M params) -- notably *larger*
than the ~1.6-2.2M-param HiFi-GAN-family generators benchmarked in
test_function/, since Vocos trades parameter count for eliminating the
upsampling stack's compute. Compare actual measured params/speed rather
than assuming this number is right.
"""
import torch
from torch import nn

from .convnext import VocosBackbone
from .heads import ISTFTHead


class VocosGenerator(nn.Module):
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
        # No weight_norm anywhere in this architecture (LayerNorm-based, not
        # weight-normed convs like the HiFi-GAN family) -- kept for
        # interface parity with the other Generator classes.
        pass
