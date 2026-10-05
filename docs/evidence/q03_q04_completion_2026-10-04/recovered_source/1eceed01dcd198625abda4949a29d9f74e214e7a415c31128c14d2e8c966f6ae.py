# Reconstructed from memory of gemelo-ai/vocos's `vocos/heads.py`
# (ISTFTHead) -- see convnext.py's docstring for the confidence caveat that
# applies here too.
"""Turns the backbone's per-frame features into a waveform via a predicted
STFT (log-magnitude + phase per bin) and a *fixed* inverse STFT -- the
piece that replaces HiFi-GAN/BigVGAN's entire ConvTranspose1d upsampling
stack. This is why Vocos is fast: the only learned resolution-changing
operation left is `torch.istft` itself, which isn't learned at all."""
import torch
from torch import nn


class ISTFTHead(nn.Module):
    def __init__(self, dim: int, n_fft: int, hop_length: int, win_length: "int | None" = None):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        # out_dim = n_fft + 2 = 2 * (n_fft // 2 + 1): log-magnitude and
        # phase for every one-sided STFT frequency bin.
        self.out = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(self.win_length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, dim] (backbone output, channel-last)
        x = self.out(x).transpose(1, 2)  # [B, n_fft + 2, T]
        log_mag, phase = x.chunk(2, dim=1)
        # exp() to keep magnitude positive; clamp guards against inf blowing
        # up istft early in training when log_mag is still unconstrained.
        mag = torch.exp(log_mag).clamp(max=1e2)
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        # cuFFT (torch.istft's backend on CUDA) doesn't support bf16/fp16,
        # same constraint mel_processing.spectrogram_torch works around.
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.complex(real.float(), imag.float())
            audio = torch.istft(
                spec, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                window=self.window, center=True,
            )
        return audio.unsqueeze(1)  # [B, 1, T_wav]
