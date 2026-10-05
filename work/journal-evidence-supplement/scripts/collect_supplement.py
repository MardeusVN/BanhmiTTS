"""Supplement collection (2026-10-05). READ-ONLY on all sources; no checkpoint is
unpickled (files are only hashed as bytes). Copies minimal source files into
source-files/, and writes derived/ JSON for: SEQ skipped-step deduplication,
baseline degenerate-duration warnings, Harvard-log runtime fingerprints vs. current
installed files, current scorer/checkpoint byte hashes, current-vs-Q01 source hashes.
Usage (WSL, system python3): collect_supplement.py <package_root>
"""
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import sys

PKG = sys.argv[1]
SF = os.path.join(PKG, "source-files")
DV = os.path.join(PKG, "derived")
os.makedirs(SF, exist_ok=True)
os.makedirs(DV, exist_ok=True)
iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


copied = []
def cp(src, sub):
    d = os.path.join(SF, sub, src.strip("/").replace("/", "__"))
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if not os.path.isfile(src):
        copied.append({"source": src, "status": "MISSING"}); return
    shutil.copy2(src, d)
    st = os.stat(src)
    copied.append({"source": src, "copy": os.path.relpath(d, PKG), "sha256": sha(d), "bytes": st.st_size,
                   "source_mtime_utc": iso(st.st_mtime), "source_ctime_utc": iso(st.st_ctime)})


# 1. Training logs and per-session hparams (contemporaneous records)
for f in ["/home/capstone/baseline_v2_noclip/train.log", "/tmp/mrf_111_train.log", "/tmp/mrf_111_resume_1000.log",
          "/tmp/mrf_111_resume_1500.log", "/tmp/seq111_final.log", "/tmp/seq111_final_resume2.log", "/tmp/seq111_final_resume3.log"]:
    cp(f, "training_logs")
for f in sorted(glob.glob("/home/capstone/{baseline_v2_noclip,mrf_111_run_500ep,seq111_final}/lightning_logs/version_*/hparams.yaml".replace("{", "").replace("}", ""))):
    pass
for run in ["baseline_v2_noclip", "mrf_111_run_500ep", "seq111_final"]:
    for f in sorted(glob.glob(f"/home/capstone/{run}/lightning_logs/version_*/hparams.yaml")) + glob.glob(f"/home/capstone/{run}/hparams.yaml"):
        cp(f, "hparams")
for f in ["/home/capstone/scripts/launch_baseline_v2_noclip.sh", "/home/capstone/scripts/resume_baseline_v2_withclip.sh"]:
    cp(f, "launch_scripts")
# Harvard runtime pieces not already copied earlier: launcher is in journal package; add UTMOSv2 install metadata
for f in glob.glob("/home/capstone/env/lib/python3.10/site-packages/utmosv2-*.dist-info/direct_url.json") + \
         glob.glob("/home/capstone/env/lib/python3.10/site-packages/utmosv2-*.dist-info/METADATA") + \
         glob.glob("/home/capstone/env/lib/python3.10/site-packages/openai_whisper-*.dist-info/METADATA"):
    cp(f, "scorer_install_metadata_current")

# 2. SEQ skipped steps, deduplicated across DDP ranks
skip = {}
for f in ["/tmp/seq111_final.log", "/tmp/seq111_final_resume2.log", "/tmp/seq111_final_resume3.log"]:
    lines = [l for l in open(f, errors="replace") if "Discarded optimizer step" in l]
    keys, mx, ex = set(), 0, []
    for l in lines:
        m = re.search(r"optimizer_idx=(\d+).*Skipped (\d+) of (\d+).*\(epoch, batch_idx, phoneme_lengths\)=\((\d+), (\d+),", l)
        if m:
            keys.add((int(m[1]), int(m[4]), int(m[5]))); mx = max(mx, int(m[2]))
    skip[f] = {"log_lines": len(lines), "unique_(optimizer_idx,epoch,batch_idx)": len(keys), "max_per_rank_skipped_counter": mx,
               "events": sorted(keys), "first_line_example": lines[0].strip()[:400] if lines else None}
# baseline degenerate warnings
bl = open("/home/capstone/baseline_v2_noclip/train.log", errors="replace").read().splitlines()
deg = [i for i, l in enumerate(bl) if "degenerate duration" in l]
rest = [i for i, l in enumerate(bl) if "Restoring states" in l]
skip["baseline_degenerate_duration_warnings"] = {
    "count": len(deg), "first_line_no": deg[0] + 1 if deg else None, "last_line_no": deg[-1] + 1 if deg else None,
    "restore_line_nos": [i + 1 for i in rest], "before_first_restore": sum(i < rest[0] for i in deg),
    "between_restores": sum(rest[0] < i < rest[1] for i in deg), "after_second_restore": sum(i > rest[1] for i in deg),
    "example": bl[deg[0]][:300] if deg else None}
for f in ["/tmp/mrf_111_train.log", "/tmp/mrf_111_resume_1000.log", "/tmp/mrf_111_resume_1500.log"]:
    t = open(f, errors="replace").read()
    skip[f] = {"discarded_step_lines": t.count("Discarded optimizer step"), "degenerate_duration_lines": t.count("degenerate duration")}
skip["note"] = ("Each SEQ event appears once per DDP rank (2 ranks). 'Discarded optimizer step' logic exists only in the SEQ-era code; "
                "absence in baseline/MRF logs reflects code absence, not absence of non-finite gradients. No ModelCheckpoint "
                "'reached ... saving model' lines exist in any log (non-verbose callback): selection history survives only as callback state in checkpoints.")
json.dump(skip, open(os.path.join(DV, "training_log_events.json"), "w"), indent=1)

# 3. Harvard-log warning-site fingerprints vs current installed files
L = open("/tmp/harvard_run_all.log", errors="replace").read()
fp = []
for path_re, file_ in [(r"(/home/capstone/env/lib/python3.10/site-packages/torch/nn/utils/weight_norm\.py):(\d+)", None),
                       (r"(/home/capstone/piper_env/lib/python3.10/site-packages/torch/nn/utils/weight_norm\.py):(\d+)", None),
                       (r"(/home/capstone/env/lib/python3.10/site-packages/whisper/transcribe\.py):(\d+)", None),
                       (r"(/home/capstone/env/lib/python3.10/site-packages/utmosv2/_core/model/_common\.py):(\d+)", None),
                       (r"(/home/capstone/env/lib/python3.10/site-packages/pytorch_lightning/utilities/imports\.py):(\d+)", None)]:
    m = re.search(path_re, L)
    if not m:
        fp.append({"pattern": path_re, "found_in_log": False}); continue
    p, ln = m[1], int(m[2])
    cur = open(p, errors="replace").read().splitlines()
    fp.append({"file": p, "line_in_runtime_warning": ln, "current_line_text": cur[ln - 1].strip() if ln <= len(cur) else None,
               "current_file_sha256": sha(p), "current_file_lines": len(cur)})
rt = {"harvard_log": "/tmp/harvard_run_all.log", "harvard_log_sha256": sha("/tmp/harvard_run_all.log"),
      "utmos_checkpoint_lines": sorted(set(re.findall(r"Loaded checkpoint from (\S+)", L))),
      "utmos_checkpoint_line_count": len(re.findall(r"Loaded checkpoint from", L)),
      "whisper_cpu_warning_count": L.count("Performing inference on CPU"),
      "numpy_deprecation_mentions": sorted(set(re.findall(r"Deprecated NumPy [0-9.]+", L))),
      "warning_site_fingerprints": fp,
      "not_in_log": ["CPU model", "OS", "thread count", "package versions", "Whisper weights path/hash", "UTMOSv2 weights hash", "git commit"]}
json.dump(rt, open(os.path.join(DV, "harvard_runtime_fingerprints.json"), "w"), indent=1)

# 4. Current byte hashes of large artifacts not copied (checkpoints, scorer weights)
big = {}
for p in ["/home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt",
          "/home/capstone/mrf_111_run_500ep/checkpoints/best-epoch=1386-val_loss_mel=18.7681.ckpt",
          "/home/capstone/seq111_final/checkpoints/best-epoch=1442-val_loss_mel=19.0136.ckpt",
          "/home/capstone/piper_original/lj-med_1000.ckpt",
          "/home/dev/.cache/whisper/small.pt", "/home/dev/.cache/utmosv2/models/fusion_stage3/fold0_s42_best_model.pth"]:
    st = os.stat(p)
    big[p] = {"sha256_now": sha(p), "bytes": st.st_size, "mtime_utc": iso(st.st_mtime), "ctime_utc": iso(st.st_ctime)}
big["note"] = "Byte hashes computed now; files were not unpickled. These confirm present bytes only."
json.dump(big, open(os.path.join(DV, "large_artifact_hashes_now.json"), "w"), indent=1)

# 5. Current WSL source vs Q01 snapshot (22:07Z, 2026-10-03)
q01 = json.load(open(f"{PKG}/../../docs/evidence/q01_2026-10-04/FILE_MANIFEST.json"))
q01_items = q01 if isinstance(q01, list) else (q01.get("files") or q01.get("entries") or [])
q01 = {it["source"]: it["sha256"] for it in q01_items if isinstance(it, dict) and "source" in it}
cmp_ = {}
for f in sorted(glob.glob("/home/capstone/BanhmiTTS/banhmi_train/**/*.py", recursive=True)):
    if "__pycache__" in f:
        continue
    cmp_[f] = {"sha256_now": sha(f), "sha256_q01_snapshot": q01.get(f), "equal": q01.get(f) == sha(f)}
summary = {"files": len(cmp_), "equal": sum(v["equal"] for v in cmp_.values()), "missing_in_q01": [k for k, v in cmp_.items() if v["sha256_q01_snapshot"] is None],
           "different": [k for k, v in cmp_.items() if v["sha256_q01_snapshot"] and not v["equal"]]}
json.dump({"q01_snapshot_time_utc": "2026-10-03T22:07:47Z (archive name q01_2026-10-03T220747Z)", "summary": summary, "files": cmp_},
          open(os.path.join(DV, "wsl_source_vs_q01_snapshot.json"), "w"), indent=1)
json.dump(copied, open(os.path.join(DV, "copied_source_files.json"), "w"), indent=1)
print(json.dumps({"copied": sum("copy" in c for c in copied), "missing": [c["source"] for c in copied if c.get("status")],
                  "seq_unique_skips": {k: v.get("unique_(optimizer_idx,epoch,batch_idx)") for k, v in skip.items() if isinstance(v, dict)},
                  "q01_compare": summary, "fingerprints": [(x.get("file", "?").split("site-packages/")[-1], x.get("line_in_runtime_warning"), x.get("current_line_text")) for x in fp]}, indent=1))
