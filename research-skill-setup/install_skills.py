"""Installs the hifi-journal-skills bundle into a repository (project scope).

1. Verifies every extracted file against BUNDLE_MANIFEST.json (SHA-256) and
   refuses to install anything if a single hash mismatches.
2. Copies .agents/skills/<name> and .claude/skills/<name> for the 11 expected
   skills. Per file: identical -> left untouched; different -> existing copy
   backed up under research-skill-setup/backup_<ts>/ before replacing;
   missing -> added. Never deletes anything at the destination.
3. Copies the bundle's lock/manifest files into research-skill-setup/.
Writes a JSON log of every action. Usage: install_skills.py <extract_dir> <repo>
"""
import datetime
import hashlib
import json
import os
import shutil
import sys

EXPECTED = ["research-workflow", "evidence-audit", "research-compact", "scientific-critical-thinking",
            "scientific-writing", "literature-review", "citation-management", "statistical-analysis",
            "scientific-visualization", "peer-review", "venue-templates"]
SETUP_FILES = ["BUNDLE_MANIFEST.json", "SKILLS_LOCK.json", "LOCAL_SKILLS_LOCK.json", "HAPPY_PATH_RESEARCH_SKILLS.md"]

src, repo = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
setup_dir = os.path.join(repo, "research-skill-setup")
ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
backup_dir = os.path.join(setup_dir, f"backup_{ts}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


manifest = json.load(open(os.path.join(src, "BUNDLE_MANIFEST.json"), encoding="utf-8"))
log = {"source_extract": src, "repo": repo, "started": ts, "manifest_entries": len(manifest),
       "hash_mismatch": [], "missing_from_extract": [], "unlisted_in_manifest": [],
       "added": [], "unchanged": [], "replaced_with_backup": [], "setup_files": []}

# 1. Verify extract against manifest.
for rel, want in manifest.items():
    p = os.path.join(src, rel)
    if not os.path.isfile(p):
        log["missing_from_extract"].append(rel)
    elif sha(p) != want:
        log["hash_mismatch"].append(rel)
for root, _, files in os.walk(src):
    for fn in files:
        rel = os.path.relpath(os.path.join(root, fn), src).replace(os.sep, "/")
        if rel not in manifest and rel != "BUNDLE_MANIFEST.json":
            log["unlisted_in_manifest"].append(rel)
present = {agent: sorted(os.listdir(os.path.join(src, agent, "skills"))) for agent in (".agents", ".claude")}
log["skills_in_bundle"] = present
ok = (not log["hash_mismatch"] and not log["missing_from_extract"]
      and all(present[a] == sorted(EXPECTED) for a in present))
log["bundle_verified"] = ok
if not ok:
    json.dump(log, open(os.path.join(os.path.dirname(src), "install_log_FAILED.json"), "w"), indent=1)
    sys.exit("Bundle verification failed -- nothing installed. See install_log_FAILED.json")

# 2. Install skills.
for agent in (".agents", ".claude"):
    for name in EXPECTED:
        s_root = os.path.join(src, agent, "skills", name)
        for root, _, files in os.walk(s_root):
            for fn in files:
                s = os.path.join(root, fn)
                rel = os.path.relpath(s, src)
                d = os.path.join(repo, rel)
                relp = rel.replace(os.sep, "/")
                if os.path.exists(d):
                    if sha(d) == sha(s):
                        log["unchanged"].append(relp)
                        continue
                    b = os.path.join(backup_dir, rel)
                    os.makedirs(os.path.dirname(b), exist_ok=True)
                    shutil.copy2(d, b)
                    log["replaced_with_backup"].append({"file": relp, "backup": os.path.relpath(b, repo).replace(os.sep, "/")})
                else:
                    log["added"].append(relp)
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(s, d)

# 3. Setup/lock files go to research-skill-setup/, never the repo root.
os.makedirs(setup_dir, exist_ok=True)
for fn in SETUP_FILES:
    s, d = os.path.join(src, fn), os.path.join(setup_dir, fn)
    if os.path.exists(d) and sha(d) != sha(s):
        b = os.path.join(backup_dir, fn)
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copy2(d, b)
        action = "replaced_with_backup"
    else:
        action = "unchanged" if os.path.exists(d) else "added"
    shutil.copy2(s, d)
    log["setup_files"].append({"file": f"research-skill-setup/{fn}", "action": action})

log["finished"] = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
json.dump(log, open(os.path.join(setup_dir, "install_log.json"), "w"), indent=1)
print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in log.items()
                  if k not in ("skills_in_bundle",)}, indent=1))
