"""Manual, transparent FLOPs/MACs counter for Conv1d/ConvTranspose1d --
the two op types that dominate compute in this Generator by a wide margin
(activations/norms are negligible in comparison). Avoids depending on a
third-party library's counting convention (MACs vs 2xMACs=FLOPs varies
across tools) -- uses the standard, paper-universal convention:
  MACs (Conv1d)          = out_elements * (in_channels / groups) * kernel_size
  MACs (ConvTranspose1d) = in_elements  * (out_channels / groups) * kernel_size
  FLOPs = 2 * MACs (one multiply + one add per MAC)
Bias adds are counted separately (out_elements, negligible vs the conv
term) for completeness.
"""
import sys

sys.path.insert(0, "/home/capstone/BanhmiTTS")
import torch
from torch import nn

from banhmi_train.vits.modules.generator import Generator

COMMON = dict(
    initial_channel=192,
    resblock_kernel_sizes=(3, 5, 7),
    resblock_dilation_sizes=((1, 2), (2, 6), (3, 12)),
    upsample_rates=(8, 8, 4),
    upsample_initial_channel=256,
    upsample_kernel_sizes=(16, 16, 8),
)

SR = 22050
HOP = 256


def count_flops(model, T):
    macs = {"total": 0}
    handles = []

    def hook_conv1d(module, inp, out):
        out_elements = out.numel()
        k = module.kernel_size[0]
        cin_per_group = module.in_channels // module.groups
        m = out_elements * cin_per_group * k
        macs["total"] += m

    def hook_convtranspose1d(module, inp, out):
        in_elements = inp[0].numel()
        k = module.kernel_size[0]
        cout_per_group = module.out_channels // module.groups
        m = in_elements * cout_per_group * k
        macs["total"] += m

    for m in model.modules():
        if isinstance(m, nn.ConvTranspose1d):
            handles.append(m.register_forward_hook(hook_convtranspose1d))
        elif isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(hook_conv1d))

    x = torch.randn(1, 192, T)
    with torch.no_grad():
        model(x)

    for h in handles:
        h.remove()
    return macs["total"]


def report(kind, gen):
    gen.eval()
    with torch.no_grad():
        gen.remove_weight_norm()
    n_params = sum(p.numel() for p in gen.parameters())

    # Standard convention: report per 1 second of generated audio.
    T_1s = round(SR / HOP)  # ~86 latent frames = 1.00s of audio at this hop
    macs_1s = count_flops(gen, T_1s)
    gflops_1s = macs_1s * 2 / 1e9

    print(f"=== {kind} (params={n_params:,}) ===")
    print(f"  T={T_1s} latent frames (~1.00s audio)")
    print(f"  MACs: {macs_1s/1e9:.4f} GMACs")
    print(f"  FLOPs: {gflops_1s:.4f} GFLOPs / second of audio")
    return {"params": n_params, "gflops_per_sec": gflops_1s, "gmacs_per_sec": macs_1s / 1e9}


torch.manual_seed(0)
baseline_gen = Generator(resblock="2", use_snake=False, **COMMON)
r_baseline = report("Baseline (resblock=2)", baseline_gen)

print()
torch.manual_seed(0)
mrf_gen = Generator(resblock="mrf", use_snake=True, mb_expansion=(1, 1, 1), **COMMON)
r_mrf = report("MRF (resblock=mrf, expansion=1,1,1)", mrf_gen)

print()
print("=== So sanh ===")
print(f"  Params: baseline={r_baseline['params']:,}  MRF={r_mrf['params']:,}  "
      f"(MRF nhe hon {(1-r_mrf['params']/r_baseline['params'])*100:.1f}%)")
print(f"  GFLOPs/s: baseline={r_baseline['gflops_per_sec']:.4f}  MRF={r_mrf['gflops_per_sec']:.4f}  "
      f"(MRF it hon {(1-r_mrf['gflops_per_sec']/r_baseline['gflops_per_sec'])*100:.1f}%)")

print()
torch.manual_seed(0)
seq_gen = Generator(resblock="mb", use_snake=True, mb_expansion=(1, 1, 1), **COMMON)
r_seq = report("SEQ (resblock=mb, expansion=1,1,1)", seq_gen)

print()
print("=== So sanh 3 model ===")
print(f"  Params: baseline={r_baseline['params']:,}  MRF={r_mrf['params']:,}  SEQ={r_seq['params']:,}")
print(f"  SEQ nhe hon baseline: {(1-r_seq['params']/r_baseline['params'])*100:.1f}%")
print(f"  SEQ nhe hon MRF:      {(1-r_seq['params']/r_mrf['params'])*100:.1f}%")
print(f"  GFLOPs/s: baseline={r_baseline['gflops_per_sec']:.4f}  MRF={r_mrf['gflops_per_sec']:.4f}  SEQ={r_seq['gflops_per_sec']:.4f}")
print(f"  SEQ it FLOPs hon baseline: {(1-r_seq['gflops_per_sec']/r_baseline['gflops_per_sec'])*100:.1f}%")
print(f"  SEQ it FLOPs hon MRF:      {(1-r_seq['gflops_per_sec']/r_mrf['gflops_per_sec'])*100:.1f}%")

# Size on disk (FP32, generator-only): 4 bytes/param
for name, r in [('Baseline', r_baseline), ('MRF', r_mrf), ('SEQ', r_seq)]:
    size_mb = r['params'] * 4 / (1024**2)
    print(f"  {name} size (FP32, 4B/param): {size_mb:.2f} MB")
