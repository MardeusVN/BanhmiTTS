"""Writes code-excerpts.md and evidence-index.json for the MobileNetV2 verification package.
Paths are relative to the BanhmiTTS repository root (Piper paths relative to its sibling clone).
Usage (from the BanhmiTTS root): python work/mobilenetv2-verification/scripts/build_excerpts_and_index.py
"""
import hashlib
import json
import os
import subprocess

ROOT = os.getcwd()
PKG = os.path.join(ROOT, "work", "mobilenetv2-verification")
PIPER = os.path.normpath(os.path.join(ROOT, "..", "piper", "src", "python", "piper_train", "vits"))
REC = "docs/evidence/q03_q04_completion_2026-10-04/recovered_source/cb9875ea1cec5c2028013043b7922b147d724ad70e29b0e3139e331c5211da7f.py"

SPANS = [
    ("banhmi_train/vits/utils/resblocks.py", [(1, 17, "imports"), (70, 104, "ResBlock2 (HiFi-GAN baseline block)"), (107, 172, "ResBlockInverted: docstring, __init__, forward")]),
    ("banhmi_train/vits/modules/generator.py", [(18, 22, "INVERTED_RESBLOCKS"), (26, 56, "Generator signature, defaults, activation selection"), (58, 73, "upsampling stack"), (74, 141, "block construction mb / mrf / HiFi-GAN"), (142, 169, "final activation, conv_post, forward")]),
    ("banhmi_train/vits/utils/normalization.py", [(25, 38, "LeakyReLUActivation"), (40, 84, "SnakeBeta")]),
    ("banhmi_train/vits/utils/commons.py", [(18, 24, "init_weights, get_padding")]),
    ("banhmi_train/vits/training.py", [(198, 214, "discriminator construction incl. MRD")]),
    ("banhmi_train/vits/modules/discriminators.py", [(1, 12, "module docstring (UnivNet-style MRD, EdgeTTS addition)"), (97, 108, "MPD incl. DiscriminatorS"), (111, 169, "DiscriminatorR + MultiResolutionDiscriminator")]),
    ("banhmi_train/BigVGan/activations.py", [(1, 15, "provenance note (official BigVGAN port; anti-aliasing remark)"), (45, 78, "SnakeBeta (port)")]),
    ("configs/banhmi_mb_sequential_111.yaml", [(1, 80, "SEQ config (current file)")]),
    ("configs/banhmi_mrf.yaml", [(1, 80, "MRF config (current file)")]),
    ("PIPER:models.py", [(299, 376, "Piper Generator (reference HiFi-GAN decoder)")]),
    ("PIPER:modules.py", [(323, 375, "Piper ResBlock2")]),
]


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


index = {
    "created": "2026-10-04",
    "repository_root": "BanhmiTTS",
    "repository_head": git("rev-parse", "HEAD"),
    "working_tree_changes_in_cited_files": git("status", "--short", "--", "banhmi_train/vits", "configs"),
    "piper_head": subprocess.run(["git", "-C", os.path.join(PIPER, "..", "..", "..", ".."), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "note": "sha256_bytes = hash of the file bytes on disk now; sha256_lf_text = hash after removing CR, used to compare with recovered editor-history text and the WSL copy.",
    "sources": [],
}
md = ["# Code excerpts", "",
      f"Repository `BanhmiTTS` HEAD `{index['repository_head']}`; Piper clone HEAD `{index['piper_head']}`.",
      f"Tracked changes in cited paths: `{index['working_tree_changes_in_cited_files'] or 'none'}`.",
      "These are CURRENT files (category A). Historical runtime bytes were not recorded.", ""]
for rel, spans in SPANS:
    path = os.path.join(PIPER, rel[6:]) if rel.startswith("PIPER:") else os.path.join(ROOT, rel)
    shown = ("../piper/src/python/piper_train/vits/" + rel[6:]) if rel.startswith("PIPER:") else rel
    b = open(path, "rb").read()
    lines = b.decode("utf-8").splitlines()
    ent = {"path": shown, "kind": "code/config (current)", "sha256_bytes": sha_bytes(b),
           "sha256_lf_text": sha_bytes(b.replace(b"\r\n", b"\n")), "locators": [f"L{a}-L{min(z, len(lines))}: {d}" for a, z, d in spans]}
    index["sources"].append(ent)
    md.append(f"## `{shown}`\nSHA-256 (bytes) `{ent['sha256_bytes']}`; LF-text `{ent['sha256_lf_text']}`\n")
    for a, z, d in spans:
        z = min(z, len(lines))
        md.append(f"### L{a}–L{z} — {d}\n```{'yaml' if rel.endswith('.yaml') else 'python'}")
        md += [f"{i:4d}  {lines[i - 1]}" for i in range(a, z + 1)]
        md.append("```\n")
rb = open(os.path.join(ROOT, REC), "rb").read()
index["sources"].append({"path": REC, "kind": "historical source candidate (recovered editor text, Q03 §11)",
                         "sha256_bytes": sha_bytes(rb), "sha256_lf_text": sha_bytes(rb.replace(b"\r\n", b"\n")),
                         "locators": ["ResBlockInverted class; last editor state before MRF v0..v2 and SEQ v0..v2 launches (edit 2026-09-09T18:49Z)"],
                         "equals_current_resblocks_lf_text": sha_bytes(rb.replace(b"\r\n", b"\n")) == sha_bytes(open(os.path.join(ROOT, "banhmi_train/vits/utils/resblocks.py"), "rb").read().replace(b"\r\n", b"\n"))})
for rel, kind, loc in [
    ("docs/evidence/q03_q04_completion_2026-10-04/SOURCE_HISTORY_RECOVERY.json", "prior-round agent output", "phase_source_candidates.{mrf_v0..seq_v2}.last_observed_editor_state"),
    ("docs/mbconv_resblock_report.md", "author/agent note", "L1-L24 scope; L66-L85 zero-init fix; L87-L107 expansion sweep incl. 'closer to MobileNetV1'; L109-L123 kernel sweep"),
    ("README.md", "repository README", "no MobileNet/inverted-residual mention (grep)"),
    ("work/mobilenetv2-verification/evidence/checkpoint_decoder_state_dict.json", "recomputed (state_dict key/shape read)", "per model: hparams_stored, inverted_blocks_derived, ups_shapes"),
    ("work/mobilenetv2-verification/evidence/transcript_excerpt_2026-09-09.md", "transcript excerpt (author/assistant account)", "session e735f766 lines 22444, 22453, 22456, 22469"),
    ("banhmi_train/vits/modules/discriminators.py", "code (current)", "L1-L12 docstring 'UnivNet-style, EdgeTTS addition'; L27 DiscriminatorS; L97-L108 MPD incl. DiscriminatorS; L111-L153 DiscriminatorR; L156-L169 MRD, resolutions L157"),
    ("banhmi_train/BigVGan/activations.py", "code (current, port of official BigVGAN)", "L1-L9 provenance + 'omits BigVGAN's anti-aliasing' note; L45-L78 SnakeBeta"),
    ("../EdgeTTS/src/python/piper_train/vits/models.py", "code (EdgeTTS, sibling repo)", "L763 DiscriminatorR; L825-L844 MultiResolutionDiscriminator with same 3 resolutions"),
    ("test_function/compare_generators.py", "code (current sweep script)", "L1-L28 method docstring; L54 imports production ResBlockInverted; L66-L80 LR/config; L554-L568 noexpand ablation; L765-L781 AdamW loop; L814-L826 CLI"),
    ("work/mobilenetv2-verification/evidence/expansion_sweep_transcript_extract.md", "transcript-recorded tool output (H)", "50 sweep/benchmark commands 2026-09-09T18:00Z..09-23 with results; tables at transcript lines 22536..24768"),
    ("work/mobilenetv2-verification/evidence/expansion_runs_state_dict.json", "recomputed (state_dict shapes)", "t per stage for mbconv_run_100ep, mbconv_mrd_run_100ep, mbconv_441_run_100ep, seq/mrf runs"),
    ("work/mobilenetv2-verification/evidence/raw_t_gt1/SHA256SUMS", "byte copies of surviving t>1 logs/results/hparams", "mrf_sweep.log, mrf_noexpand.log, eval_mbconv_* (py/log/json), baseline clean eval log, hparams.yaml x3"),
    ("work/mobilenetv2-verification/evidence/literature/verified_literature.json", "literature verification record", "arXiv metadata + short ar5iv passages for 10 papers; DeepGAN/Tang/MISRNet/WaveNeXt records with verification level"),
    ("work/mobilenetv2-verification/references.bib", "bibliography (verified fields only)", "20 entries; notes mark unopened venue versions"),
    ("work/mobilenetv2-verification/evidence/author_docs/MRF_1_1_1_vs_HiFiGAN_baseline (2).docx", "author document (level D)", "§3 weight_norm rationale; §4.1-4.3 expansion schedule rationale; §5 params; §7 eval (leakage caveat)"),
    ("work/mobilenetv2-verification/evidence/author_docs/MRF_1_1_1_vs_HiFiGAN_baseline_(2).extracted.txt", "plain-text extraction of the author docx", "paragraph lines 1-193"),
    ("work/mobilenetv2-verification/evidence/mrf_schedule_benchmark_2026-09-10.md", "transcript-recorded tool output (H)", "MRF (X,X,1) micro-benchmark, transcript line 24550, 2026-09-10T18:04Z"),
]:
    p = os.path.join(ROOT, rel)
    b = open(p, "rb").read()
    index["sources"].append({"path": rel, "kind": kind, "sha256_bytes": sha_bytes(b), "locators": [loc]})
index["checkpoints_not_included"] = [
    {"model": m, "path": p, "sha256": h} for m, p, h in [
        ("HiFi-GAN ResBlock2", "/home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt", "921b0f6d7bfc82e4"),
        ("Parallel-IR", "/home/capstone/mrf_111_run_500ep/checkpoints/best-epoch=1386-val_loss_mel=18.7681.ckpt", "7ab302dcd80af326"),
        ("Sequential-IR", "/home/capstone/seq111_final/checkpoints/best-epoch=1442-val_loss_mel=19.0136.ckpt", "c4670261a9c775da"),
        ("Piper", "/home/capstone/piper_original/lj-med_1000.ckpt", "dcf2449bdbdaad09")]]
index["checkpoints_not_included_note"] = "sha256 prefixes; full hashes in evidence/checkpoint_decoder_state_dict.json"
index["paper"] = {
    "title": "MobileNetV2: Inverted Residuals and Linear Bottlenecks",
    "authors": "Sandler, Howard, Zhu, Zhmoginov, Chen",
    "url": "https://arxiv.org/abs/1801.04381", "pdf_url": "https://arxiv.org/pdf/1801.04381",
    "version_read": "arXiv v4 (PDF stamp '21 Mar 2019')", "accessed": "2026-10-04T14:39Z",
    "pdf_sha256_as_downloaded": "1f4c30fa6b938c0b7a4d82bc274077dbece70e7cd553a69f591eba7482b51736",
    "pdf_included": False,
    "locators_used": ["Abstract & §1 p.1", "§3.1 p.2", "§3.2 p.2-3", "§3.3 p.3-4 + Fig.3", "§3.4 p.4", "Table 1 p.4",
                      "§4 p.4", "Table 2 p.5", "Fig.4(d) p.5", "§5.1 'Bottleneck Residual Block' p.6", "§6.1 p.6", "§6.4 + Fig.6 p.8"]}
index["external_sources"] = [
    {"title": "BigVGAN: A Universal Neural Vocoder with Large-Scale Training (ICLR 2023)", "authors": "Lee, Ping, Ginsburg, Catanzaro, Yoon",
     "url": "https://arxiv.org/abs/2206.04658", "version_read": "arXiv v2 (PDF stamp '16 Feb 2023')", "accessed": "2026-10-04T17:42Z",
     "pdf_sha256_as_downloaded": "50a3afa71bf30467a13994c9a306086b4e5759528900a1d80c7f50ee3f1898d7", "pdf_included": False,
     "locators_used": ["§1 contribution 1 p.2", "§2 p.2 (UnivNet MRD)", "§3.1 Discriminator + Training objectives p.3", "§3.2 p.4 (Snake)", "§3.3 p.4 (anti-aliasing)", "Fig.1 p.3"]},
    {"title": "UnivNet: A Neural Vocoder with Multi-Resolution Spectrogram Discriminators for High-Fidelity Waveform Generation",
     "authors": "Jang, Lim, Yoon, Kim, Kim", "url": "https://arxiv.org/abs/2106.07889", "version_read": "arXiv v1 (PDF stamp '15 Jun 2021')",
     "accessed": "2026-10-04T17:42Z", "pdf_sha256_as_downloaded": "97f0cd57e1299b4ed10032d636227a02de7e5532285d9383a6384994edf1a49e", "pdf_included": False,
     "locators_used": ["§3.2 p.2 (MRSD)", "Fig.1b p.2", "Fig.2b p.3", "§3.3 Eq.3-4 p.2-3", "§4.3 p.3 (STFT parameter sets)"]},
    {"title": "NVIDIA/BigVGAN activations.py (official code)", "url": "https://raw.githubusercontent.com/NVIDIA/BigVGAN/main/activations.py",
     "commit_last_touching_file": "4dbc17bc01a59f2c2bca2c19d44c48f6d7eaec64 (2024-07-17T23:45:35Z, GitHub API)", "license": "MIT (GitHub API)",
     "accessed": "2026-10-04T17:42Z", "sha256_as_downloaded": "ff2562e116399bca730929aeb07e029a61321660a4f07c3db0b8f9853c70470f", "included": False,
     "locators_used": ["class Snake (docstring ref arXiv:2006.08195)", "class SnakeBeta: 'SnakeBeta := x + 1/b * sin^2 (xa)', alpha_logscale option"]},
    {"title": "Neural Networks Fail to Learn Periodic Functions and How to Fix It (Snake activation)", "authors": "Ziyin, Liu; Hartwig, Tilman; Ueda, Masahito",
     "url": "https://arxiv.org/abs/2006.08195", "citation_date": "2020-06-15", "accessed": "2026-10-04T17:50Z", "read": "arXiv abstract-page citation metadata only (not the PDF)"},
]
index["literature_review"] = {"searched": "2026-10-04T17:55Z-18:15Z", "record": "evidence/literature/verified_literature.json", "bib": "references.bib", "scope_note": "non-systematic web search; each cited claim verified at source (FT/AB/MD levels in literature-review.md)"}
open(os.path.join(PKG, "code-excerpts.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
json.dump(index, open(os.path.join(PKG, "evidence-index.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("sources:", len(index["sources"]), "| recovered == current:",
      [s["equals_current_resblocks_lf_text"] for s in index["sources"] if "equals_current_resblocks_lf_text" in s])
