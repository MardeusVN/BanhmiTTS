"""Illustrate the cached LJ037-0003 waveform and linear magnitude spectrogram.

Reads float storage bytes without executing pickle. The shape and stride of
this specific cached tensor were checked with pickletools: (513,99), (1,513).
NumPy independently checks the cached spectrogram against the repository's
reflect-padding, periodic-Hann, and magnitude formula. No model is run.
"""

import json
import zipfile
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MANIFEST = ROOT / "training_output/ljspeech/medium/dataset.jsonl"
with MANIFEST.open(encoding="utf-8") as handle:
    for line in handle:
        record = json.loads(line)
        if Path(record["audio_path"]).stem == "LJ037-0003":
            break
    else:
        raise RuntimeError("LJ037-0003 is absent from the manifest")


def read_float_storage(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.namelist()
        byte_order = next((name for name in entries if name.endswith("/byteorder")), None)
        if byte_order is not None and archive.read(byte_order).strip() != b"little":
            raise RuntimeError("Expected little-endian storage")
        key = next(name for name in entries if name.endswith("/data/0"))
        return np.frombuffer(archive.read(key), dtype="<f4").copy()


waveform = read_float_storage(ROOT / record["audio_norm_path"])
storage = read_float_storage(ROOT / record["audio_spec_path"])
assert len(waveform) == 25501 and len(storage) == 513 * 99
spectrogram = storage.reshape(99, 513).T

sr, n_fft, hop, pad = 22050, 1024, 256, 384
padded = np.pad(waveform, (pad, pad), mode="reflect")
frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
complex_spec = np.fft.rfft(frames * window, axis=1)
computed = np.sqrt(complex_spec.real ** 2 + complex_spec.imag ** 2 + 1e-6).T
assert np.allclose(spectrogram, computed, atol=2e-5, rtol=2e-4)

frame_idx = 6  # The seventh column, using zero-based indices.
start = (frame_idx * hop - pad) / sr
end = (frame_idx * hop - pad + n_fft) / sr
frequencies = np.arange(n_fft // 2 + 1) * sr / n_fft
peak_bin = int(np.argmax(spectrogram[:, frame_idx]))
times = np.arange(len(waveform)) / sr

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(3, 1, figsize=(9, 8), layout="constrained",
                         gridspec_kw={"height_ratios": [1, 1, 1.45]})
fig.suptitle('Từ waveform đến phổ biên độ: LJ037-0003 — “Eyewitnesses”',
             fontsize=13, fontweight="bold")

axes[0].plot(times, waveform, color="#24608c", linewidth=0.65)
axes[0].axvspan(start, end, color="#d99b21", alpha=0.32,
               label="Khung số 6: 1024 mẫu ≈ 46,44 ms")
axes[0].set(title="1. Waveform: 25.501 mẫu âm thanh", xlabel="Thời gian (s)",
            ylabel="Biên độ", xlim=(0, len(waveform) / sr))
axes[0].legend(loc="upper right", fontsize=8.5)

axes[1].plot(frequencies, spectrogram[:, frame_idx], color="#237c69", linewidth=1.1)
axes[1].scatter(frequencies[peak_bin], spectrogram[peak_bin, frame_idx],
                color="#b86800", s=25, zorder=4)
axes[1].annotate("Bin 48 ≈ 1033,59 Hz\nBiên độ phổ ≈ 58,59",
                 xy=(frequencies[peak_bin], spectrogram[peak_bin, frame_idx]),
                 xytext=(3300, 43), fontsize=9,
                 arrowprops={"arrowstyle": "->", "color": "#657381"})
axes[1].set(title="2. Phổ của một khung: 513 giá trị biên độ theo tần số",
            xlabel="Tần số (Hz)", ylabel="Biên độ phổ", xlim=(0, sr / 2), ylim=(0, 65))

# Frame centers occur at (m*hop + n_fft/2 - pad)/sr; half-hop edges start at 0.
time_edges = np.arange(spectrogram.shape[1] + 1) * hop / sr
frequency_edges = np.clip((np.arange(514) - 0.5) * sr / n_fft, 0, sr / 2)
mesh = axes[2].pcolormesh(time_edges, frequency_edges, spectrogram,
                          shading="flat", cmap="magma", vmin=0,
                          vmax=float(spectrogram.max()), rasterized=True)
axes[2].axvline((frame_idx * hop + 128) / sr, color="#62ecce", linewidth=1,
                linestyle="--", label="Cột số 6")
axes[2].set(title="3. Ghép 99 khung thành spectrogram kích thước 513 × 99",
            xlabel="Thời gian (s)", ylabel="Tần số (Hz)",
            xlim=(0, len(waveform) / sr), ylim=(0, sr / 2))
axes[2].legend(loc="upper right", fontsize=8.5)
fig.colorbar(mesh, ax=axes[2], label="Biên độ phổ (thang tuyến tính)", pad=0.02)

for axis in axes[:2]:
    axis.grid(alpha=0.18)
for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)

for extension in ("png", "pdf", "svg"):
    fig.savefig(OUT / ("waveform_to_linear_spectrogram_example." + extension), dpi=300)
fig.savefig(OUT / "waveform_to_linear_spectrogram_example_preview.png", dpi=135)
plt.close(fig)

summary = {"utterance_id": "LJ037-0003", "waveform_samples": len(waveform),
           "spectrogram_shape": list(spectrogram.shape), "sample_rate": sr,
           "n_fft": n_fft, "win_length": n_fft, "hop_length": hop,
           "reflect_padding_per_side": pad, "frame_index_zero_based": frame_idx,
           "frame_start_seconds": start, "frame_end_seconds": end,
           "peak_bin_in_example_frame": peak_bin,
           "peak_frequency_hz": float(frequencies[peak_bin]),
           "peak_magnitude": float(spectrogram[peak_bin, frame_idx]),
           "numpy_cache_max_abs_difference": float(np.max(np.abs(computed - spectrogram))),
           "display_scale": "linear magnitude; no log/dB conversion"}
(OUT / "waveform_to_linear_spectrogram_example.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary))
