# Reconstructed from memory of the official charactr/vocos (gemelo-ai/vocos)
# repo's `vocos/modules.py` (ConvNeXtBlock) and `vocos/models.py`
# (VocosBackbone) -- Vocos: Siuzdak, "Closing the gap between time-domain
# and Fourier-based neural vocoders for high-quality audio synthesis"
# (ICLR 2024).
#
# CONFIDENCE NOTE (read before trusting this as ground truth): unlike
# BigVGan/, which I ported with high confidence and could sanity-check
# against a well-known, widely-reproduced reference, this is a best-effort
# reconstruction of a less-memorized repo. The overall shape -- 1D ConvNeXt
# blocks (depthwise conv -> LayerNorm -> pointwise MLP w/ GELU -> LayerScale
# -> residual) run at the *input's own frame rate*, no upsampling anywhere
# in the backbone -- I'm confident in. Exact default hyperparameters
# (dim/intermediate_dim/num_layers/eps) and minor init details may not
# match the released config byte-for-byte. Treat this as "Vocos-inspired",
# not a verified port, until checked against the actual repo.
import torch
from torch import nn


class ConvNeXtBlock(nn.Module):
    """1D adaptation of a ConvNeXt block (Liu et al., "A ConvNet for the
    2020s"): one large-kernel depthwise conv (spatial mixing) followed by a
    channel-mixing MLP (the "inverted bottleneck" -- expand 4x, GELU,
    project back), each channel scaled by a learnable, near-zero-init
    LayerScale before the residual add (stabilizes deep stacks at init)."""

    def __init__(self, dim: int, intermediate_dim: int, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # [B, C, T] -> [B, T, C] (LayerNorm/Linear operate channel-last)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)  # [B, T, C] -> [B, C, T]
        return residual + x


class VocosBackbone(nn.Module):
    """Stack of ConvNeXt blocks running entirely at the *input's* time
    resolution (no upsampling/downsampling anywhere) -- this is Vocos's
    core departure from HiFi-GAN/BigVGAN's Generator, which upsamples to
    the waveform's sample rate via ConvTranspose1d. All the resolution
    change happens in the ISTFTHead instead (see heads.py), which is a
    fixed, non-learned inverse-FFT, not a learned conv stack."""

    def __init__(
        self,
        input_channels: int,
        dim: int = 512,
        intermediate_dim: int = 1536,
        num_layers: int = 8,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList(
            [
                ConvNeXtBlock(dim, intermediate_dim, layer_scale_init_value=1.0 / num_layers)
                for _ in range(num_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, dim, 1)

    def forward(self, x: torch.Tensor, g=None) -> torch.Tensor:
        # x: [B, input_channels, T] -> [B, T, dim] (channel-last, ready for a Linear head)
        x = self.embed(x)
        if g is not None:
            x = x + self.cond(g)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        x = self.final_layer_norm(x.transpose(1, 2))
        return x
