---
name: research-compact
description: Save or resume a research-writing checkpoint with source fingerprints. Use before context compaction, a tool switch, or a new session.
---

# Research checkpoint

Read `RESEARCH_PROJECT.json`. Its `state_dir` points to this project's memory in the parent folder.
Keep evolving memory outside the installed skill directories.
The journal and report have separate checkpoints, ledgers, and decisions.

## Save

Save after a plan, audited section, or review milestone, and before a context reset or tool switch.
Do not wait for context exhaustion.
Write `work/checkpoint-next.md` with this exact identity line: `Project: <project_id>`.
Include the objective, phase, files changed, accepted decisions, claim IDs, unresolved contradictions, missing evidence, and next action.
Include the exact commands run, their outcomes, and PDF inspection status.
Include source paths and locators, not copies of raw files.
Distinguish author decisions from AI suggestions. Never upgrade a verification status through summarization.
Aim for approximately 400–800 words. Preserve essential uncertainty when extra detail is necessary.

From the project directory, run the bundled script:

```sh
python3 <skill-dir>/scripts/checkpoint.py save --project-root . --summary work/checkpoint-next.md
```

The script saves `CURRENT.md`, `FILES.json`, and the previous checkpoint under `history/`.
Read the resulting checkpoint once to confirm that it preserves the important limits.
This operation saves files. It does not invoke the host's context compaction.
For Claude Code, the user can then use `/compact` or start a new session.
For Codex, resume from these files in the current or a new session.

## Resume

Run the script with `verify --project-root .` before relying on the checkpoint.
Read `CURRENT.md`, the writing plan's next unit, and the corresponding ledger entries.
If fingerprints changed, inspect the changed files before factual edits.
Treat affected claim audits as stale until the evidence is checked again.
Unchanged bytes establish file continuity, not factual correctness.
Read the relevant original evidence before asserting a claim.
Do not read every history file or the entire skill library by default.

For the schema and script limits, read [references/checkpoint.md](references/checkpoint.md).
