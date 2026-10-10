"""Builds evidence-index.json for the supplement package (run from the BanhmiTTS root):
    python work/journal-evidence-supplement/scripts/build_index.py
Every file in the package is hashed now; origin locators come from derived/copied_source_files.json
(source path, source mtime/ctime) or from the file's role. Prior-package files cited by this package
are re-checked for existence and hashed now.
"""
import datetime
import hashlib
import json
import os

ROOT = os.getcwd()
PKG = os.path.join(ROOT, "work", "journal-evidence-supplement")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


copied = {}
for name in ("copied_source_files.json", "followup_copied_files.json"):
    for c in json.load(open(os.path.join(PKG, "derived", name))):
        if c.get("copy"):
            copied[c["copy"].replace("\\", "/")] = c
# Files copied outside collect_supplement.py; byte equality with the origin checked 2026-10-05 (sha256sum on WSL).
TRANSCRIPT = "C:/Users/duyng/.claude/projects/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project/e735f766-5eed-4505-86cd-77ec3a53ef24.jsonl"
MANUAL = {
    "source-files/count_scripts/count_flops.py": ("WSL:/tmp/count_flops.py", {"source_mtime_utc": "2026-09-19T21:15:06Z", "first_output_record": "transcript L28903 2026-09-19T21:15:09Z", "runtime_hash": None}),
    "source-files/count_scripts/count_flops_seq.py": ("WSL:/tmp/count_flops_seq.py", {"source_mtime_utc": "2026-09-30T17:50:44Z", "first_output_record": "transcript L32267 2026-09-30T17:50:49Z", "runtime_hash": None}),
    "source-files/count_scripts/count_params.py": ("WSL:/home/capstone/scripts/harvard/count_params.py", {"source_mtime_utc": "2026-10-03T20:33:15Z", "first_output_record": "transcript L33836 2026-10-03T20:33:22Z", "runtime_hash": None}),
    "source-files/count_scripts/count_outputs_transcript_records.md": (TRANSCRIPT + " lines L23613, L28740, L28903, L32267, L33836", {"record_sha256": "per entry in file", "runtime_hash": None}),
    "source-files/transcript_excerpts_2026-10-03.md": (TRANSCRIPT + " lines L33343, L33590-33591, L33634-33635, L33639, L33645", {"record_sha256": "per entry in file", "runtime_hash": None}),
    "source-files/transcript_excerpts_followup_2026-10-05.md": (TRANSCRIPT + " lines L1, L227-228, L32420, L32424, L32480-32481, L32834, L32841; 789d504d-fccc-4c74-9d7b-d2cb1197e5a1.jsonl lines L114-115",
                                                               {"record_sha256": "per entry in file", "runtime_hash": None}),
}
ROLE = [
    ("source-files/q01_ENVIRONMENT_AT_ARCHIVE", "near_contemporaneous_record: Q01 environment snapshot 2026-10-03T22:08:16Z (53 min after the Harvard run)",
     "Self-labelled 'CURRENT environment at archive time'; bridged to the run only by same WSL boot + no recorded installs (see followup-2026-10-05.md §3)."),
    ("source-files/training_logs/", "original_raw: training stdout log (contemporaneous)", "Copied bytes; mtime/ctime of source recorded; no runtime hash existed."),
    ("source-files/hparams/", "original_raw: Lightning hparams.yaml per session (contemporaneous)", "Written by Lightning at session start; not hash-locked at the time."),
    ("source-files/launch_scripts/", "original_raw: launch/resume shell script", "Current bytes of the script file; execution record is the training log."),
    ("source-files/scorer_install_metadata_current/", "current_environment: installed package metadata", "Describes the CURRENT install, not the historical run."),
    ("source-files/count_scripts/count_outputs", "transcript_record: verbatim tool output", "Captured by the assistant session; record sha256 given per entry."),
    ("source-files/count_scripts/", "original_raw: counting script (current bytes)", "Script bytes now; earlier versions not hash-locked."),
    ("source-files/transcript_excerpts", "transcript_record: verbatim tool_use/tool_result", "Transcript file itself not included (growing)."),
    ("derived/", "recomputed_this_round: derived from sources by scripts/collect_supplement.py", "Derived; see generating script."),
    ("scripts/", "script_this_round", "Read-only collection/indexing."),
]
entries = []
for r, _, fs in os.walk(PKG):
    for f in sorted(fs):
        p = os.path.join(r, f)
        rel = os.path.relpath(p, PKG).replace(os.sep, "/")
        if rel == "evidence-index.json":
            continue
        typ, lim = "report_this_round (Markdown synthesis; not primary evidence)", "Synthesis; cite the underlying sources."
        for pre, t, l in ROLE:
            if rel.startswith(pre):
                typ, lim = t, l
                break
        c = copied.get(rel)
        loc, origin = (c["source"], {"source_mtime_utc": c.get("source_mtime_utc"), "source_ctime_utc": c.get("source_ctime_utc"),
                                     "recorded_observed_at_utc": c.get("recorded_observed_at_utc"),
                                     "runtime_hash": None}) if c else MANUAL.get(rel, (None, None))
        if rel.startswith("source-files/count_scripts/") and rel.endswith(".py"):
            lim = "Byte-equal to origin on 2026-10-05; mtime is an observation only, not proof these bytes ran at the recorded output."
        entries.append({"path": rel, "sha256_now": sha(p), "bytes": os.path.getsize(p), "source_type": typ,
                        "original_locator": loc, "origin_recorded": origin, "limits": lim})

PRIOR = ["journal-evidence-package/JOURNAL_EVIDENCE_CONTEXT.md", "journal-evidence-package/evidence-manifest.csv",
         "journal-evidence-package/evidence/A_inventory/checkpoint_metadata_now.json",
         "journal-evidence-package/evidence/B_harvard/raw/harvard_run_all.log",
         "journal-evidence-package/evidence/B_harvard/raw/scripts_original/run_all.sh",
         "journal-evidence-package/evidence/B_harvard/raw/scripts_original/synth_banhmi.py",
         "journal-evidence-package/evidence/B_harvard/raw/scripts_original/synth_piper.py",
         "journal-evidence-package/evidence/B_harvard/raw/scripts_original/score.py",
         "journal-evidence-package/evidence/B_harvard/raw/scripts_original/build_harvard_testset.py",
         "journal-evidence-package/evidence/B_harvard/wav_inventory.csv",
         "journal-evidence-package/evidence/C_data_split/data_split_checks_recomputed.json",
         "journal-evidence-package/evidence/C_data_split/prior_round_q03/TENSORBOARD_VAL_HEADS.json",
         "journal-evidence-package/evidence/C_data_split/prior_round_q03/MRF_SPLIT_RECONSTRUCTED_VALIDATED.json",
         "journal-evidence-package/evidence/C_data_split/prior_round_q03/baseline_v0_to_baseline_v2_flows.py.diff",
         "journal-evidence-package/evidence/C_data_split/prior_round_q03/mrf_v0_to_seq_v0_training.py.diff",
         "journal-evidence-package/evidence/D_architecture/counts_banhmi_recomputed.json",
         "journal-evidence-package/evidence/D_architecture/counts_piper_recomputed.json",
         "journal-evidence-package/evidence/E_onnx_ptq/onnx_inventory_inspected_now.json",
         "journal-evidence-package/evidence/E_onnx_ptq/historical_calibration60_recomputed.json",
         "work/mobilenetv2-verification/mobilenetv2-verification.md", "work/mobilenetv2-verification/author-responses.md",
         "work/mobilenetv2-verification/expansion-sweep.md", "work/mobilenetv2-verification/evidence-index.json",
         "docs/evidence/q01_2026-10-04/FILE_MANIFEST.json",
         "docs/evidence/q03_q04_completion_2026-10-04/SOURCE_HISTORY_RECOVERY.json"]
prior = []
for rel in PRIOR:
    p = os.path.join(ROOT, rel)
    prior.append({"path_from_BanhmiTTS_root": rel, "exists_2026_10_05": os.path.isfile(p), "sha256_now": sha(p) if os.path.isfile(p) else None})

large = json.load(open(os.path.join(PKG, "derived", "large_artifact_hashes_now.json")))
idx = {
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "package": "work/journal-evidence-supplement",
    "method_note": ("Read-only. No checkpoint unpickled in this round (bytes hashed; pickle bytes searched for key strings). "
                    "Earlier rounds (2026-10-04/05) read checkpoints with torch.load(weights_only=False); fields derived from those reads are labelled in the reports."),
    "files": entries,
    "prior_package_files": prior,
    "large_artifacts_not_included": [{"path": k, **v, "reason": "model weights / large file; hash only"} for k, v in large.items() if k != "note"],
}
json.dump(idx, open(os.path.join(PKG, "evidence-index.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(entries), "files;", sum(p["exists_2026_10_05"] for p in prior), "/", len(prior), "prior files exist")
print("missing prior:", [p["path_from_BanhmiTTS_root"] for p in prior if not p["exists_2026_10_05"]])
