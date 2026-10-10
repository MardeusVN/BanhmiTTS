"""Follow-up collection (2026-10-05), read-only. Run on WSL with system python3:
    python3 /mnt/c/.../journal-evidence-supplement/scripts/collect_followup.py
Answers two open items: (a) when the MRD STFT window became Hann; (b) environment records for the
Harvard run (2026-10-03 18:53-21:15Z).
- Checkpoints: only the zip member data.pkl is read as bytes and searched for key names. Nothing is unpickled.
- Transcripts: raw JSONL lines are quoted verbatim with the sha256 of the line.
- Git: read-only commands.
"""
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = "/mnt/c/Users/duyng/OneDrive/Documents/Repository/FPT-Graduation-Project"
TDIR = "/mnt/c/Users/duyng/.claude/projects"
MAIN_T = TDIR + "/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project/e735f766-5eed-4505-86cd-77ec3a53ef24.jsonl"
SECOND_T = TDIR + "/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project/789d504d-fccc-4c74-9d7b-d2cb1197e5a1.jsonl"
Q01_ENV = "/home/capstone/paper_evidence/q01_2026-10-03T220747Z/ENVIRONMENT_AT_ARCHIVE.json"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def utc(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat()


def dump(obj, rel):
    with open(os.path.join(PKG, rel), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def git(repo, *args):
    r = subprocess.run(["git", "-c", "safe.directory=*", "-C", repo, *args], capture_output=True, text=True)
    return r.stdout.strip()


# ---- (a1) every checkpoint under /home/capstone: MRD present? which window buffer keys? ----
rows = []
for p in sorted(glob.glob("/home/capstone/**/*.ckpt", recursive=True)):
    row = {"path": p, "bytes": os.path.getsize(p), "mtime_utc_observed": utc(os.path.getmtime(p))}
    try:
        z = zipfile.ZipFile(p)
        b = z.read([n for n in z.namelist() if n.endswith("data.pkl")][0])
    except Exception as e:  # noqa: BLE001
        row["error"] = type(e).__name__
        rows.append(row)
        continue
    row["mrd_keys_present"] = b"model_d_mrd" in b
    row["mrd_window_keys"] = sorted({m.decode() for m in re.findall(rb"model_d_mrd\.discriminators\.\d\.(?:hann_window|window)", b)})
    row["decoder_istft_window_key"] = b"model_g.dec.head.istft.window" in b
    rows.append(row)
hifi_mrd = [r for r in rows if r.get("mrd_keys_present") and not r.get("decoder_istft_window_key")]
summary = {
    "checkpoints_scanned": len(rows),
    "hifigan_family_with_mrd": len(hifi_mrd),
    "hifigan_family_with_mrd_and_hann_window_keys": sum(1 for r in hifi_mrd if any(k.endswith("hann_window") for k in r["mrd_window_keys"])),
    "earliest_mtime_hifigan_mrd": min((r["mtime_utc_observed"] for r in hifi_mrd), default=None),
    "note": ("mtime is an observation about when the file was last written, not a code version. Vocos-decoder runs "
             "(key model_g.dec.head.istft.window) use a different MRD class whose buffer is named 'window'."),
}
dump({"method": "zip member data.pkl read as bytes; regex on key strings; no unpickling", "summary": summary, "checkpoints": rows},
     "derived/mrd_window_all_checkpoints_static.json")

# ---- (a2) git history ----
B = WIN + "/BanhmiTTS"
E = WIN + "/EdgeTTS"
F = "banhmi_train/vits/modules/discriminators.py"
first = subprocess.run(["git", "-c", "safe.directory=*", "-C", B, "show", "9fe33bd:" + F], capture_output=True, text=True).stdout


def commits(repo, *args):
    """Commit list without e-mail addresses (personal data); e-mails are only compared."""
    out = []
    for line in git(repo, "log", "--format=%H|%aI|%an|%ae|%s", *args).splitlines():
        h, t, n, e, s = line.split("|", 4)
        out.append({"commit": h, "author_time": t, "author_name": n, "_email": e, "subject": s})
    return out


bc = commits(B, "--all", "--", F)
ec = commits(E, "-S", "hann_window", "--", "src/python/piper_train/vits/models.py")
ref = next((c["_email"] for c in bc if c["commit"].startswith("66274eb")), None)
for c in bc + ec:
    c["same_author_email_as_66274eb"] = c.pop("_email") == ref
dump({
    "banhmi_commits_touching_file": bc,
    "banhmi_first_commit_lines_with_window_or_stft": [f"{i}: {l}" for i, l in enumerate(first.splitlines(), 1) if re.search(r"window|stft", l, re.I)],
    "banhmi_worktree_lines_with_window": [f"{i}: {l}" for i, l in enumerate(open(os.path.join(B, F), encoding="utf-8").read().splitlines(), 1) if "window" in l],
    "banhmi_first_commit_docstring_lines_7_10": first.splitlines()[6:10],
    "edgetts_commits_adding_hann_window_in_models_py": ec,
    "note": ("Commit author identifies who committed, not who wrote each line. 66274eb is a bulk commit (2026-09-28). "
             "E-mail addresses are omitted; only whether they equal the 66274eb author e-mail is kept."),
}, "derived/mrd_window_git_history.json")

# ---- transcripts: earliest record of every project transcript; install commands between WSL boot and Q01 archive ----
tfiles = glob.glob(TDIR + "/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project*/**/*.jsonl", recursive=True)
btime = int(re.search(r"btime (\d+)", open("/proc/stat").read()).group(1))
boot = datetime.datetime.fromtimestamp(btime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
pat = re.compile(r"pip3?\s+(install|uninstall)|-m\s+pip\s+(install|uninstall)|conda\s+(install|remove)|apt(-get)?\s+(install|upgrade)|setup\.py\s+(install|develop)")
earliest, installs = {}, []
for f in tfiles:
    for i, l in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        t = d.get("timestamp") or ""
        if t and (f not in earliest or t < earliest[f]):
            earliest[f] = t
        if not (boot <= t <= "2026-10-03T22:09:00Z"):
            continue
        c = d.get("message", {}).get("content") if isinstance(d.get("message"), dict) else None
        for b in c if isinstance(c, list) else []:
            if b.get("type") == "tool_use" and b.get("name") in ("Bash", "PowerShell") and pat.search(b["input"].get("command", "")):
                installs.append({"file": os.path.basename(f), "line": i, "timestamp": t, "command_head": b["input"]["command"][:240]})
dump({
    "wsl_boot_utc_from_proc_stat_btime": boot,
    "observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "transcript_files_scanned": len(tfiles),
    "earliest_record_overall": min(earliest.values()),
    "earliest_record_per_file": {os.path.relpath(k, TDIR): v for k, v in sorted(earliest.items(), key=lambda x: x[1])},
    "install_commands_between_boot_and_q01_archive": sorted(installs, key=lambda x: x["timestamp"]),
    "limits": ("Only commands issued through recorded Claude Code sessions are visible. Commands typed in a separate terminal are not. "
               "The boot time is read now (2026-10-05); a boot time earlier than the Harvard run means the WSL VM was not restarted between the run and now."),
}, "derived/environment_bracketing.json")

# ---- Q01 environment record: copy bytes ----
dst = os.path.join(PKG, "source-files", "q01_ENVIRONMENT_AT_ARCHIVE_2026-10-03T220816Z.json")
shutil.copyfile(Q01_ENV, dst)
dump([{"copy": "source-files/" + os.path.basename(dst), "source": "WSL:" + Q01_ENV, "sha256_source": sha_file(Q01_ENV),
       "sha256_copy": sha_file(dst), "source_mtime_utc": utc(os.path.getmtime(Q01_ENV)),
       "recorded_observed_at_utc": json.load(open(Q01_ENV))["observed_at_utc"]}], "derived/followup_copied_files.json")

# ---- verbatim transcript records ----
REC = [
    (MAIN_T, 1, "first record of the main transcript (session start)"),
    (MAIN_T, 227, "Read of BanhmiTTS vits/modules/discriminators.py (command)"),
    (MAIN_T, 228, "Read output: line 118 already registers hann_window"),
    (MAIN_T, 32420, "piper_env: install torch<2 from CPU index (command)"),
    (MAIN_T, 32424, "piper_env torch version after that install"),
    (MAIN_T, 32480, "piper_env: print torch version (command)"),
    (MAIN_T, 32481, "piper_env torch version output"),
    (MAIN_T, 32834, "env: print Lightning and torch versions (command)"),
    (MAIN_T, 32841, "env versions output, 43 min before the Harvard launch"),
    (SECOND_T, 114, "machine specs (command), other session"),
    (SECOND_T, 115, "machine specs output"),
]
cache = {}
out = ["# Transcript records used by the 2026-10-05 follow-up", "",
       "Verbatim tool_use/tool_result content. 'record sha256' hashes the raw JSONL line. Long outputs are cut where marked.", ""]
for path, ln, label in REC:
    if path not in cache:
        cache[path] = open(path, encoding="utf-8").read().split("\n")
    raw = cache[path][ln - 1]
    d = json.loads(raw)
    out.append(f"## {os.path.basename(path)[:8]} L{ln} · {d.get('timestamp')} · {label} · record sha256 `{hashlib.sha256(raw.encode()).hexdigest()}`")
    out.append("")
    c = d.get("message", {}).get("content")
    body = []
    for b in c if isinstance(c, list) else []:
        if b.get("type") == "tool_use":
            body.append(json.dumps(b["input"], ensure_ascii=False))
        elif b.get("type") == "tool_result":
            s = b.get("content")
            s = s if isinstance(s, str) else "\n".join(x.get("text", "") for x in s if isinstance(x, dict))
            if ln == 228:  # keep the DiscriminatorR block only
                j = s.find("class DiscriminatorR")
                s = "[…]\n" + s[j:j + 2200] + "\n[… cut …]"
            body.append(s[:3000] + ("\n[… cut …]" if len(s) > 3000 and ln != 228 else ""))
        elif b.get("type") == "text":
            body.append(b["text"][:500])
    if ln == 1:
        body = [f"type={d.get('type')} (content omitted; only the timestamp is used)"]
    out += ["```text", "\n".join(body), "```", ""]
open(os.path.join(PKG, "source-files", "transcript_excerpts_followup_2026-10-05.md"), "w", encoding="utf-8").write("\n".join(out))
print(json.dumps(summary, indent=1))
print("boot", boot, "installs", len(installs), "earliest", min(earliest.values()))
