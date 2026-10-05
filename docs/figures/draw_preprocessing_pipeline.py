"""Render the paper's data pipeline as editable SVG, vector PDF, and 600-dpi PNG.

Describes the baseline/MRF/SEQ data path. The unused F0 branch is omitted.
Dataset partition sizes and historical split equivalence are not asserted.
Run this script with Python and matplotlib to regenerate the adjacent files.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})

INK = "#203447"
EDGE = "#607282"
PANEL = "#BAC4CD"
TEXT_FILL = "#EFF5FA"
AUDIO_FILL = "#EEF6F3"
NEUTRAL_FILL = "#F5F6F8"

fig = plt.figure(figsize=(7.2, 6.5), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 7.2), ylim=(0, 6.5))
ax.set_axis_off()
labels = []


def panel(x, y, w, h, label):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
        facecolor="white", edgecolor=PANEL, linewidth=0.8, zorder=0,
    ))
    ax.text(x + 0.17, y + h - 0.21, label, ha="left", va="center",
            fontsize=10, fontweight="bold", color=INK, zorder=4)


def box(x, y, w, h, title, detail, fill=NEUTRAL_FILL, detail_size=8.2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.055",
        facecolor=fill, edgecolor=EDGE, linewidth=0.85, zorder=2,
    ))
    title_y = y + h - 0.16
    detail_y = y + (0.16 if "\n" not in detail else 0.215)
    title_text = ax.text(x + w / 2, title_y, title, ha="center", va="center",
                         fontsize=9.1, fontweight="bold", color=INK, zorder=3)
    detail_text = ax.text(x + w / 2, detail_y, detail, ha="center", va="center",
                          fontsize=detail_size, linespacing=1.32, color=INK, zorder=3)
    labels.extend([(title_text, (x, y, w, h)), (detail_text, (x, y, w, h))])


def arrow(points):
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=EDGE, linewidth=0.9,
                solid_capstyle="round", zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                  mutation_scale=9, linewidth=0.9,
                                  color=EDGE, shrinkA=0, shrinkB=1.3, zorder=1))


panel(0.12, 1.87, 6.96, 4.48, "(a) Offline preprocessing")
panel(0.12, 0.16, 6.96, 1.53, "(b) Training-time data preparation")

left, right, width = 0.38, 3.87, 2.92
lc, rc = left + width / 2, right + width / 2

box(2.1, 5.46, 3.0, 0.55, "LJSpeech dataset", "Dataset directory")
# Both branches originate from the same dataset directory; IDs pair text and WAVs.
ax.plot([3.6, 3.6], [5.46, 5.29], color=EDGE, linewidth=0.9, zorder=1)
ax.plot([lc, rc], [5.29, 5.29], color=EDGE, linewidth=0.9, zorder=1)
arrow([(lc, 5.29), (lc, 5.11)])
arrow([(rc, 5.29), (rc, 5.11)])

box(left, 4.59, width, 0.52, "metadata.csv",
    "Utterance IDs + normalized transcripts", TEXT_FILL, detail_size=8)
box(right, 4.59, width, 0.52, "wavs/", "Speech recordings (.wav)", AUDIO_FILL)

box(left, 3.22, width, 0.70, "Phoneme Encoding",
    "eSpeak-ng (en-us) → NFD → IDs\nBOS / interleaved blanks / EOS", TEXT_FILL, detail_size=8)
box(right, 3.73, width, 0.62, "Waveform preparation",
    "Mono / 22.05 kHz / float32", AUDIO_FILL)

box(right, 2.79, width, 0.69, "Linear magnitude spectrogram",
    "STFT: FFT/window 1024, hop 256\nHann window / 513 frequency bins", AUDIO_FILL)

arrow([(lc, 4.59), (lc, 3.92)])
arrow([(rc, 4.59), (rc, 4.35)])
arrow([(rc, 3.73), (rc, 3.48)])

box(0.70, 1.99, 5.80, 0.55, "Paired data cache and manifest",
    "Phoneme IDs / waveform / linear spectrogram")

# Merge the two paired utterance representations into one manifest record.
ax.plot([lc, lc, rc, rc], [3.22, 2.665, 2.665, 2.79],
        color=EDGE, linewidth=0.9, zorder=1)
arrow([(3.6, 2.665), (3.6, 2.54)])

# Preserve the waveform as well as its STFT; this edge bypasses the STFT box.
arrow([(6.79, 4.04), (6.94, 4.04), (6.94, 2.265), (6.50, 2.265)])
ax.text(7.035, 3.17, "waveform", rotation=90, ha="center", va="center",
        fontsize=7.4, color=EDGE)

box(0.36, 0.48, 2.02, 0.67, "Dataset partitioning",
    "Train / validation / test", detail_size=7.9)
box(2.64, 0.48, 1.75, 0.67, "Batch collation",
    "Padding + lengths", detail_size=8)
box(4.65, 0.48, 2.16, 0.67, "Log-mel features",
    "80 mel bands\nFor reconstruction loss", detail_size=8)

arrow([(3.6, 1.99), (3.6, 1.31), (1.37, 1.31), (1.37, 1.15)])
arrow([(2.38, 0.815), (2.64, 0.815)])
arrow([(4.39, 0.815), (4.65, 0.815)])

ax.text(3.6, 0.29, "Cached linear spectrograms are also used by the posterior encoder.",
        ha="center", va="center", fontsize=7.8, color=INK)

# Verify that every box label fits before exporting publication artifacts.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for artist, (x, y, w, h) in labels:
    extent = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
    if extent.x0 < x + 0.035 or extent.x1 > x + w - 0.035:
        raise RuntimeError(f"Label overflows horizontally: {artist.get_text()!r}")
    if extent.y0 < y + 0.035 or extent.y1 > y + h - 0.035:
        raise RuntimeError(f"Label overflows vertically: {artist.get_text()!r}")

stem = OUT / "preprocessing_pipeline"
for extension in ("svg", "pdf", "png"):
    fig.savefig(stem.with_suffix("." + extension), dpi=600)
fig.savefig(OUT / "preprocessing_pipeline_preview.png", dpi=160)
plt.close(fig)

caption = (
    "Data preprocessing and training-time preparation for the baseline, MRF, and SEQ models. "
    "The LJSpeech dataset directory provides metadata.csv and the wavs/ subdirectory, "
    "with transcripts and recordings paired by utterance ID. "
    "The Phoneme Encoding block converts normalized transcripts from the last metadata column "
    "to phoneme IDs through eSpeak-ng phonemization, Unicode NFD normalization, and ID mapping "
    "with BOS, interleaved blanks, and EOS. Speech recordings are represented as mono waveforms "
    "at 22.05 kHz and 513-bin linear magnitude spectrograms. "
    "The paired records are cached for subsequent dataset partitioning and batch collation. "
    "The posterior encoder consumes linear spectrograms; 80-band log-mel features are computed "
    "during training for the reconstruction loss."
)
stem.with_suffix(".caption.txt").write_text(caption + "\n", encoding="utf-8")
stem.with_suffix(".tex").write_text(
    "% Requires \\usepackage{graphicx}. Place preprocessing_pipeline.pdf beside this snippet.\n"
    "\\begin{figure*}[t]\n"
    "  \\centering\n"
    "  \\includegraphics[width=\\textwidth]{preprocessing_pipeline.pdf}\n"
    "  \\caption{" + caption + "}\n"
    "  \\label{fig:data-preprocessing}\n"
    "\\end{figure*}\n",
    encoding="utf-8",
)
print("Exported: " + str(stem) + ".{svg,pdf,png,tex,caption.txt}")
