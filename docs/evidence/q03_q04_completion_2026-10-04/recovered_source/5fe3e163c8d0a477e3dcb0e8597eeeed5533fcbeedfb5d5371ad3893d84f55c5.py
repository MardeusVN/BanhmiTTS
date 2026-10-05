# Adapted from warisqr007/vocos (CC0-1.0) -- a "Streaming Vocos" fork that
# swaps every conv in `Vocos/convnext.py` for a *causal* one (padding only
# on the past side, never the future) so the network is streamable in
# fixed-size chunks. Verified against the actual source
# (src/components/{conv,convnext}.py) via raw.githubusercontent.com, not
# reconstructed from memory.
#
# SCOPE NOTE: the real fork wraps every causal conv in a full stateful
# streaming framework borrowed from Kyutai/Meta's Moshi/EnCodec code
# (`StreamingModule`, per-layer conv-state caching across chunk boundaries,
# `src/components/streaming.py`) so it can process fixed-size chunks one at
# a time with correct, seamless boundaries. That machinery isn't ported
# here -- it exists to make *incremental* chunk-by-chunk inference exact,
# which this project's benchmark harness (batch forward over one full clip
# at a time, same as Vocos/BigVGan) never exercises. What IS ported is the
# thing that actually changes the architecture's receptive field and is
# therefore relevant to a params/speed/quality comparison: causal (left-
# only) padding on every conv, so no layer ever looks at a future frame.
# For stride=1 convs (true of every conv in this backbone), one-shot batch
# causal convolution over a full clip is exactly equivalent to what
# chunked streaming inference would produce concatenated -- the state cache
# only exists upstream to avoid recomputing overlap across chunk calls, not
# to change the result.
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    """Conv1d with all padding on the left (past) side -- output at time t
    depends only on inputs at times <= t, never t+1 or later."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1, groups: int = 1):
        super().__init__()
        self.causal_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, dilation=dilation, groups=groups, padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.causal_pad, 0))
        return self.conv(x)


class ConvNeXtBlock(nn.Module):
    """Causal counterpart of `Vocos/convnext.py`'s ConvNeXtBlock: same
    depthwise-conv -> LayerNorm -> pointwise-MLP -> LayerScale -> residual
    shape, but the depthwise conv is `CausalConv1d` instead of a
    symmetrically-padded `nn.Conv1d`."""

    def __init__(self, dim: int, intermediate_dim: int, layer_scale_init_value: float, kernel_size: int = 7):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, kernel_size=kernel_size, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # [B, C, T] -> [B, T, C]
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.transpose(1, 2)  # [B, T, C] -> [B, C, T]
        return residual + x


class VocosBackbone(nn.Module):
    """Causal counterpart of `Vocos/convnext.py`'s VocosBackbone -- same
    ConvNeXt stack at the input's own frame rate, but every conv (the
    initial `embed` and every block's `dwconv`) is causal."""

    def __init__(
        self,
        input_channels: int,
        dim: int,
        intermediate_dim: int,
        num_layers: int,
        kernel_size: int = 7,
        layer_scale_init_value: Optional[float] = None,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.embed = CausalConv1d(input_channels, dim, kernel_size=kernel_size)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        layer_scale_init_value = layer_scale_init_value or 1 / num_layers
        self.convnext = nn.ModuleList(
            [
                ConvNeXtBlock(dim, intermediate_dim, layer_scale_init_value, kernel_size=kernel_size)
                for _ in range(num_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, dim, 1)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor, g=None) -> torch.Tensor:
        x = self.embed(x)
        if g is not None:
            x = x + self.cond(g)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        x = self.final_layer_norm(x.transpose(1, 2))
        return x
