"""Post-install verification of the research skills in a repository.
Checks: manifest hashes of installed files, both lock files, 11 SKILL.md per
agent dir with YAML name/description, referenced files exist, Codex/Claude
copies identical, Python scripts compile (py_compile only, nothing executed).
Usage: verify_skills.py <repo>  -> writes research-skill-setup/VERIFICATION.json
"""
import hashlib
import json
import os
import py_compile
import re
import sys
import tempfile

EXPECTED = ["research-workflow", "evidence-audit", "research-compact", "scientific-critical-thinking",
            "scientific-writing", "literature-review", "citation-management", "statistical-analysis",
            "scientific-visualization", "peer-review", "venue-templates"]
repo = os.path.abspath(sys.argv[1])
setup = os.path.join(repo, "research-skill-setup")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
res = {}

manifest = json.load(open(os.path.join(setup, "BUNDLE_MANIFEST.json"), encoding="utf-8"))
mm = []
for rel, want in manifest.items():
    p = os.path.join(repo, rel) if rel.startswith((".agents/", ".claude/")) else os.path.join(setup, rel)
    if not os.path.isfile(p) or sha(p) != want:
        mm.append(rel)
res["manifest_hash"] = {"checked": len(manifest), "mismatch_or_missing": mm}

lock = json.load(open(os.path.join(setup, "SKILLS_LOCK.json"), encoding="utf-8"))
local = json.load(open(os.path.join(setup, "LOCAL_SKILLS_LOCK.json"), encoding="utf-8"))
lock_mm, n = [], 0
for src_lock in (lock["skills"], local["skills"]):
    for name, entry in src_lock.items():
        files = entry.get("files", entry)
        for rel, want in files.items():
            if not isinstance(want, str):
                continue
            for agent in (".agents", ".claude"):
                n += 1
                p = os.path.join(repo, agent, "skills", name, rel)
                if not os.path.isfile(p) or sha(p) != want:
                    lock_mm.append(f"{agent}/{name}/{rel}")
res["lock_hash"] = {"checked": n, "upstream_skills": sorted(lock["skills"]), "local_skills": sorted(local["skills"]),
                    "upstream_source": [lock.get("source_repository"), lock.get("source_commit")],
                    "mismatch_or_missing": lock_mm}

skills = {}
ref_re = re.compile(r"(?<![\w/.-])((?:references|scripts|assets|agents)/[\w./-]+\.\w+)")
for agent in (".agents", ".claude"):
    base = os.path.join(repo, agent, "skills")
    for name in EXPECTED:
        d = os.path.join(base, name)
        sk = os.path.join(d, "SKILL.md")
        info = {"skill_md": os.path.isfile(sk)}
        if info["skill_md"]:
            text = open(sk, encoding="utf-8").read()
            m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
            fm = m.group(1) if m else ""
            nm = re.search(r"^name:\s*(.+)$", fm, re.M)
            info["front_matter"] = bool(m)
            info["name"] = nm.group(1).strip().strip("'\"") if nm else None
            info["name_matches_dir"] = info["name"] == name
            info["has_description"] = bool(re.search(r"^description:\s*\S", fm, re.M))
            refs = sorted(set(ref_re.findall(text)))
            info["referenced_paths"] = len(refs)
            info["missing_referenced"] = [r for r in refs if not os.path.exists(os.path.join(d, r))]
            info["license_files"] = [f for f in os.listdir(d) if f.upper().startswith(("LICENSE", "LICENCE"))]
        skills[f"{agent}/{name}"] = info
res["skills"] = skills


def tree(root):
    out = {}
    for r, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(r, f)
            out[os.path.relpath(p, root).replace(os.sep, "/")] = sha(p)
    return out


a = {k: v for k, v in tree(os.path.join(repo, ".agents", "skills")).items() if k.split("/")[0] in EXPECTED}
c = {k: v for k, v in tree(os.path.join(repo, ".claude", "skills")).items() if k.split("/")[0] in EXPECTED}
res["codex_vs_claude"] = {"files_codex": len(a), "files_claude": len(c),
                          "only_codex": sorted(set(a) - set(c)), "only_claude": sorted(set(c) - set(a)),
                          "content_differs": sorted(k for k in set(a) & set(c) if a[k] != c[k])}

comp = {}
tmp = tempfile.mkdtemp()
for agent in (".agents", ".claude"):
    for r, _, fs in os.walk(os.path.join(repo, agent, "skills")):
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(r, f)
                rel = os.path.relpath(p, repo).replace(os.sep, "/")
                try:
                    py_compile.compile(p, cfile=os.path.join(tmp, "x.pyc"), doraise=True)
                    comp[rel] = "ok"
                except py_compile.PyCompileError as e:
                    comp[rel] = f"ERROR: {e.msg[:200]}"
res["py_compile"] = {"files": len(comp), "errors": {k: v for k, v in comp.items() if v != "ok"}}

json.dump(res, open(os.path.join(setup, "VERIFICATION.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
summary = {
    "manifest_hash_fail": len(mm), "lock_hash_checked": n, "lock_hash_fail": len(lock_mm),
    "skill_md_present": sum(v["skill_md"] for v in skills.values()),
    "front_matter_ok": sum(bool(v.get("front_matter") and v.get("name_matches_dir") and v.get("has_description")) for v in skills.values()),
    "skills_with_missing_refs": {k: v["missing_referenced"] for k, v in skills.items() if v.get("missing_referenced")},
    "codex_vs_claude": {k: (len(v) if isinstance(v, list) else v) for k, v in res["codex_vs_claude"].items()},
    "py_files": len(comp), "py_compile_errors": len(res["py_compile"]["errors"]),
    "skills_without_license_file": [k for k, v in skills.items() if not v.get("license_files")],
}
print(json.dumps(summary, indent=1, ensure_ascii=False))
