"""Reads key shapes + stored metadata (no weights saved, no forward pass) of the
exploratory t>1 training runs and the t=1 runs, to derive the per-stage expansion
factor t = pw_expand.out_channels / in_channels, kernel size and blocks per stage
from the trained tensors themselves (hparams of the early runs do not store
mb_expansion). Usage (WSL main env): inspect_expansion_runs.py <out.json>
"""
import collections
import glob
import hashlib
import json
import os
import pathlib
import re
import sys

import torch

torch.serialization.add_safe_globals([pathlib.PosixPath])
RUNS = ["mbconv_run_100ep", "mbconv_mrd_run_100ep", "mbconv_441_run_100ep", "mb_sequential_111_run_1500ep",
        "seq111_NaN_ep470_ARCHIVED", "seq111_final", "mrf_111_run_500ep"]
out = {}
for r in RUNS:
    d = f"/home/capstone/{r}/checkpoints"
    cks = sorted(glob.glob(f"{d}/best-*.ckpt"))
    if r == "mbconv_441_run_100ep":
        cks += [p for p in glob.glob(f"{d}/best-epoch=12-*.ckpt") if p not in cks]
    out[r] = {}
    for p in cks:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd, hp = ck["state_dict"], dict(ck.get("hyper_parameters", {}))
        stages = collections.defaultdict(list)
        for k, v in sd.items():
            m = re.match(r"model_g\.dec\.mb_blocks\.(\d+)\.(\d+)\.pw_expand\.weight_v", k)
            if m:
                st, b = int(m[1]), int(m[2])
                dw = sd[f"model_g.dec.mb_blocks.{st}.{b}.dw.weight_v"].shape
                stages[st].append({"block": b, "C": v.shape[1], "hidden": v.shape[0], "t": v.shape[0] // v.shape[1], "dw_kernel": dw[2]})
        cb = [v for k, v in (ck.get("callbacks") or {}).items() if "ModelCheckpoint" in k]
        out[r][os.path.basename(p)] = {
            "epoch": ck.get("epoch"), "global_step": ck.get("global_step"),
            "best_model_score_in_callback": str(cb[0].get("best_model_score")) if cb else None,
            "hparams": {k: hp.get(k, "<absent>") for k in ("resblock", "mb_expansion", "mb_kernel_size", "mb_blocks_per_stage",
                                                           "use_snake", "use_mrd", "max_epochs", "gradient_clip_val", "precision", "batch_size")},
            "has_mrd": any(k.startswith("model_d_mrd.") for k in sd),
            "decoder_params_folded": sum(v.numel() for k, v in sd.items() if k.startswith("model_g.dec.") and not k.endswith("weight_g")),
            "stages": {st: sorted(v, key=lambda x: x["block"]) for st, v in sorted(stages.items())},
            "mtime_utc": __import__("datetime").datetime.utcfromtimestamp(os.stat(p).st_mtime).isoformat() + "Z",
        }
        del ck, sd
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
for r, cks in out.items():
    for n, v in cks.items():
        st = {s: [(b["t"], b["dw_kernel"]) for b in bl] for s, bl in v["stages"].items()}
        print(f"{r:32s} {n:42s} ep={v['epoch']:4} mrd={v['has_mrd']} dec_params={v['decoder_params_folded']:,} "
              f"stages(t,k)={st} hp_exp={v['hparams']['mb_expansion']} clip={v['hparams']['gradient_clip_val']}")
