#!/usr/bin/env python3
"""Drives the full PTQ exclusion sweep for both baseline (HiFi-GAN,
Conv/ConvTranspose only) and vocos_small (Vocos, Conv+ConvTranspose+MatMul),
matching QAT-Training's proven cheap-sweep methodology: no training, just
PTQ + a small WER-only eval (25 sentences) per config, to find which
exclusion set actually works before investing in QAT. Writes one result
JSON incrementally so partial progress survives a crash.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path("/home/capstone/scripts")
OUT_DIR = Path("/home/capstone/quantized_models/ptq_sweep")
PYTHON = "/home/capstone/env/bin/python"
DATASET = "/home/capstone/BanhmiTTS/training_output/ljspeech/medium/dataset.jsonl"
RESULTS_JSON = OUT_DIR / "sweep_results.json"

# (config_name, submodules_to_quantize, exclude_leaf_substrings)
CONFIGS = [
    ("none", "", ""),
    ("flow_only", "flow", ""),
    ("flow_finallayer", "flow", "conv_post,head/out"),
    ("dp_only", "dp", ""),
    ("dec_only", "dec", ""),
    ("enc_p_only", "enc_p", ""),
    ("flow_enc_p", "flow,enc_p", ""),
    ("flow_dp", "flow,dp", ""),
    ("flow_dec", "flow,dec", ""),
    ("flow_enc_p_dp", "flow,enc_p,dp", ""),
    ("enc_p_dp", "enc_p,dp", ""),
    ("enc_p_dp_finallayer", "enc_p,dp", "conv_post,head/out"),
    ("everything", "enc_p,dp,flow,dec", ""),
    ("everything_except_finallayer", "enc_p,dp,flow,dec", "conv_post,head/out"),
]


def run(cmd):
    print(f"$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r


def sweep_model(model_label: str, fp32_onnx: str, op_types: str, is_vocos: bool):
    results = {}
    if RESULTS_JSON.exists():
        results = json.loads(RESULTS_JSON.read_text())

    for name, submodules, exclude_subs in CONFIGS:
        key = f"{model_label}::{name}"
        if key in results:
            print(f"SKIP (already done) {key}", flush=True)
            continue

        int8_path = OUT_DIR / f"{model_label}_{name}.onnx"
        quant_cmd = [
            PYTHON, str(SCRIPTS / "ptq_quantize.py"),
            fp32_onnx, str(int8_path),
            "--submodules", submodules if submodules else "__none__",
            "--op-types", op_types,
            "--exclude-leaf-substrings", exclude_subs,
            "--calibration-dataset", DATASET,
            "--calibration-sentences", "60",
        ]
        if is_vocos:
            quant_cmd.append("--is-vocos")

        t0 = time.time()
        r = run(quant_cmd)
        quant_time = time.time() - t0
        if r.returncode != 0:
            print(f"QUANTIZE FAILED {key}:\n{r.stderr[-2000:]}", flush=True)
            results[key] = {"error": "quantize_failed", "stderr_tail": r.stderr[-1000:]}
            RESULTS_JSON.write_text(json.dumps(results, indent=2))
            continue
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no stdout)", flush=True)

        eval_cmd = [
            PYTHON, str(SCRIPTS / "eval_wer_cheap.py"),
            str(int8_path), "--dataset", DATASET, "--n-samples", "25",
        ]
        t0 = time.time()
        r = run(eval_cmd)
        eval_time = time.time() - t0
        if r.returncode != 0:
            print(f"EVAL FAILED {key}:\n{r.stderr[-2000:]}", flush=True)
            results[key] = {"error": "eval_failed", "stderr_tail": r.stderr[-1000:]}
            RESULTS_JSON.write_text(json.dumps(results, indent=2))
            continue

        wer = None
        for line in r.stdout.strip().splitlines():
            if line.startswith("{"):
                wer = json.loads(line)["wer"]
        size_mb = int8_path.stat().st_size / (1024 * 1024)
        results[key] = {
            "submodules": submodules, "exclude_subs": exclude_subs,
            "wer": wer, "size_mb": round(size_mb, 1),
            "quant_time_s": round(quant_time, 1), "eval_time_s": round(eval_time, 1),
        }
        print(f"DONE {key}: wer={wer} size={size_mb:.1f}MB", flush=True)
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        # Free disk: sweep is 14 configs x ~model_size each; keep only if small
        # enough to matter -- leave files in place for now, disk has room.


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "both"

    if which in ("both", "baseline"):
        print("=== BASELINE SWEEP (Conv/ConvTranspose only) ===", flush=True)
        sweep_model(
            "baseline", str(OUT_DIR / "baseline_fp32.onnx"),
            op_types="Conv,ConvTranspose", is_vocos=False,
        )
    if which in ("both", "mrf"):
        print("=== MRF SWEEP (Conv/ConvTranspose only) ===", flush=True)
        sweep_model(
            "mrf", str(OUT_DIR / "mrf_fp32.onnx"),
            op_types="Conv,ConvTranspose", is_vocos=False,
        )
    if which in ("both", "vocos_small"):
        print("=== VOCOS_SMALL SWEEP (Conv+ConvTranspose+MatMul) ===", flush=True)
        sweep_model(
            "vocos_small", str(OUT_DIR / "vocos_small_fp32.onnx"),
            op_types="Conv,ConvTranspose,MatMul", is_vocos=True,
        )

    print("SWEEP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
