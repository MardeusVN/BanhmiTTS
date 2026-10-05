# Journal research work (HiFi-MobiNet)

Applies when the task concerns the journal manuscript or its evidence. Skills: `.agents/skills/` (Codex), `.claude/skills/` (Claude Code); setup record in `research-skill-setup/`.

- Discuss in Vietnamese; write manuscript text in English.
- Use `research-workflow` to orchestrate, `evidence-audit` for claims and results, `research-compact` for checkpoints.
- Read the relevant `SKILL.md` and only the references it needs before using a skill.
- Keep author notes separate from original evidence (raw logs, result JSON/CSV, checkpoints, manifests).
- Never invent results, citations, DOIs, or experimental details.
- UTMOSv2 is a predicted score, not human MOS.
- PyTorch results do not verify an ONNX artifact.
- A non-significant p-value does not establish equivalence.
- A comparison with confounders does not establish causation.
- Do not train, export, quantize, benchmark, upload, or publish on your own initiative.
- Code reading for evidence collection follows the author's separate prompt; skill setup does not modify code.
- This is the implementation repo: there is no `RESEARCH_PROJECT.json` here. Do not copy one from the manuscript project, and do not run `check_evidence.py`/`checkpoint.py` against this repo until a suitable one exists.
