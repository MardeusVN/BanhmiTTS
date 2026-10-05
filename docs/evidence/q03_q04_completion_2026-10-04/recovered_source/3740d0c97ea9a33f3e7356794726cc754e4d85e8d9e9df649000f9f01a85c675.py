# Adapted from warisqr007/vocos's src/components/spectrogram.py
# (StreamingISTFT) and istft_head.py (ISTFTHead) -- verified against the
# actual source, non-streaming path only (see convnext.py's scope note).
"""Causal counterpart of `Vocos/heads.py`: predicts the same log-magnitude
+ phase per frame, but reconstructs via *causal* (non-centered) framing --
no window ever looks past the current frame -- instead of the "same"
(symmetric/centered) padding the non-causal ISTFTHead uses. Output is
truncated to exactly `num_frames * hop_length` samples, discarding the
trailing overlap "tail" that upstream's real streaming ISTFT would instead
carry into the next chunk; for a one-shot full-clip forward (this
project's benchmark harness) that tail is simply the last
`win_length - hop_length` samples the non-causal version would have
produced from an already-finished window, so dropping it costs a
negligible amount of audio at the very end, not a correctness gap.
"""
import torch
from torch import nn
from torch.nn import functional as F


class CausalISTFT(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [B, n_fft//2+1, F] complex
        b, _, t = spec.shape
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=1)  # [B, n_fft, F]
        frames = frames[:, : self.win_length, :] * self.window[None, :, None]

        output_size = (t - 1) * self.hop_length + self.win_length
        y = F.fold(
            frames, output_size=(1, output_size), kernel_size=(1, self.win_length), stride=(1, self.hop_length)
        )[:, 0, 0, :]

        window_sq = self.window.square().expand(1, t, -1).transpose(1, 2)
        window_envelope = F.fold(
            window_sq, output_size=(1, output_size), kernel_size=(1, self.win_length), stride=(1, self.hop_length)
        ).squeeze()
        y = y / window_envelope.clamp_min(1e-11)

        # Causal: no future context was ever used to build these frames, so
        # (unlike "same"/centered padding) there's no leading offset to
        # trim -- only the trailing tail that would need a *next* chunk to
        # finish overlap-adding, which a one-shot forward doesn't have.
        return y[:, : t * self.hop_length]


class ISTFTHead(nn.Module):
    def __init__(self, dim: int, n_fft: int, hop_length: int):
        super().__init__()
        out_dim = n_fft + 2  # log-magnitude + phase per one-sided freq bin
        self.out = nn.Linear(dim, out_dim)
        self.istft = CausalISTFT(n_fft=n_fft, hop_length=hop_length, win_length=n_fft)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, dim] (backbone output, channel-last)
        x = self.out(x).transpose(1, 2)  # [B, n_fft + 2, T]
        mag, phase = x.chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        cos_p, sin_p = torch.cos(phase), torch.sin(phase)
        # cuFFT (torch.fft's backend on CUDA) doesn't support bf16/fp16 --
        # not present upstream, added here for this project's bf16 training.
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.complex((mag * cos_p).float(), (mag * sin_p).float())
            audio = self.istft(spec)
        return audio.unsqueeze(1)  # [B, 1, T_wav]
