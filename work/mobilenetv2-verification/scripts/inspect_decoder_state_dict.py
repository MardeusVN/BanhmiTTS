"""Reads ONLY key names and tensor shapes of model_g.dec (+ discriminator key prefixes)
from the four checkpoints used for Harvard-720. No model construction, no forward pass.
Derives what shapes can show: channels, expansion (hidden/channels), depthwise
(in_channels/groups == 1 -> weight.shape[1] == 1), kernel sizes, block counts per stage,
weight-norm presence (weight_g/weight_v), absence of BatchNorm buffers, activation
parameter tensors. Shapes cannot show activation formula, forward order or source identity.
Usage (WSL main env): inspect_decoder_state_dict.py <out.json>
"""
import collections
import hashlib
import json
import pathlib
import re
import sys

import torch

torch.serialization.add_safe_globals([pathlib.PosixPath])
CK = {
    "HiFi-GAN ResBlock2 (baseline)": "/home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt",
    "Parallel-IR (MRF)": "/home/capstone/mrf_111_run_500ep/checkpoints/best-epoch=1386-val_loss_mel=18.7681.ckpt",
    "Sequential-IR (SEQ)": "/home/capstone/seq111_final/checkpoints/best-epoch=1442-val_loss_mel=19.0136.ckpt",
    "Piper (published)": "/home/capstone/piper_original/lj-med_1000.ckpt",
}
HP = ["resblock", "mb_expansion", "mb_kernel_size", "mb_blocks_per_stage", "mb_mrf_kernel_sizes",
      "resblock_kernel_sizes", "resblock_dilation_sizes", "upsample_rates", "upsample_kernel_sizes",
      "upsample_initial_channel", "use_snake", "use_mrd"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


out = {}
for name, p in CK.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    dec = {k[len("model_g.dec."):]: list(v.shape) for k, v in sd.items() if k.startswith("model_g.dec.")}
    hp = dict(ck.get("hyper_parameters", {}))
    rec = {"checkpoint": p, "sha256": sha(p), "epoch": ck.get("epoch"),
           "hparams_stored": {k: hp.get(k, "<absent>") for k in HP},
           "n_dec_tensors": len(dec),
           "batchnorm_buffers_in_dec": [k for k in dec if "running_mean" in k or "running_var" in k],
           "top_level_modules": sorted({k.split(".")[0] for k in sd}),
           "dec_keys_shapes": dec}
    blocks = collections.defaultdict(dict)
    for k, s in dec.items():
        m = re.match(r"mb_blocks\.(\d+)\.(\d+)\.(\w+)\.(\w+)", k)
        if m:
            blocks[(int(m[1]), int(m[2]))][f"{m[3]}.{m[4]}"] = s
    derived = []
    for (st, b), t in sorted(blocks.items()):
        pe, dw, pp = t.get("pw_expand.weight_v"), t.get("dw.weight_v"), t.get("pw_project.weight_v")
        derived.append({
            "stage": st, "block": b,
            "channels_in": pe[1], "hidden": pe[0], "expansion": pe[0] // pe[1],
            "pw_expand_kernel": pe[2], "dw_kernel": dw[2], "dw_in_per_group": dw[1], "dw_is_depthwise": dw[1] == 1 and dw[0] == pe[0],
            "pw_project": pp, "pw_project_kernel": pp[2],
            "weight_norm_on": [x for x in ("pw_expand", "dw", "pw_project") if f"{x}.weight_g" in t],
            "biases": [x for x in ("pw_expand", "dw", "pw_project") if f"{x}.bias" in t],
            "act_params": {x: t.get(f"{x}.alpha") and [t.get(f"{x}.alpha"), t.get(f"{x}.beta")] for x in ("act1", "act2")},
            "act_after_project_params_present": any(k.startswith("act3") for k in t),
        })
    rec["inverted_blocks_derived"] = derived
    rec["blocks_per_stage"] = dict(collections.Counter(st for st, _ in blocks))
    rec["ups_shapes"] = {k: v for k, v in dec.items() if k.startswith("ups.") and k.endswith("weight_v")}
    rec["activation_param_tensors_outside_blocks"] = {k: v for k, v in dec.items() if k.startswith(("pre_up_snakes", "final_snake"))}
    rb = {k: v for k, v in dec.items() if k.startswith("resblocks.") and k.endswith("weight_v")}
    rec["resblock2_conv_shapes"] = rb
    out[name] = rec
    del ck, sd
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
for name, r in out.items():
    print(f"== {name}: epoch {r['epoch']} sha {r['sha256'][:12]} dec tensors {r['n_dec_tensors']} BN buffers {len(r['batchnorm_buffers_in_dec'])}")
    print("   hparams:", {k: v for k, v in r["hparams_stored"].items() if v != "<absent>"})
    print("   blocks/stage:", r["blocks_per_stage"], "| ups:", r["ups_shapes"])
    for d in r["inverted_blocks_derived"]:
        print(f"   s{d['stage']}b{d['block']}: ch={d['channels_in']} hid={d['hidden']} exp={d['expansion']} dwk={d['dw_kernel']} depthwise={d['dw_is_depthwise']} "
              f"wn={d['weight_norm_on']} bias={d['biases']} act1={d['act_params']['act1']} act3_present={d['act_after_project_params_present']}")
    print("   act tensors outside blocks:", r["activation_param_tensors_outside_blocks"] or "none")
    print("   resblock2 convs:", len(r["resblock2_conv_shapes"]), list(r["resblock2_conv_shapes"].items())[:3])
    print("   top-level modules:", r["top_level_modules"])
