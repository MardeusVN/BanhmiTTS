# Checkpoint contract

`RESEARCH_PROJECT.json` defines `project_id`, `state_dir`, and `checkpoint_globs`.
The state directory must be inside the project's parent directory, outside the project itself.
The installed configuration uses `../research-state/journal` or `../research-state/essay`.

`FILES.json` records the project ID, save time, summary hash, and hashes of tracked project files.
Tracked files include the configured globs and local sources named in `work/claim-ledger.json`.
URLs do not receive fingerprints. Preserve access dates and exact source locators in the ledger.
The script reports added, changed, missing, and untracked checkpoint files.
It cannot preserve conversation details that the summary omits.
It cannot detect semantic errors in a summary or a source.
It cannot determine whether the ledger covers the full manuscript.

Exit codes: `0` for a saved or matching checkpoint, `1` for changed files, `2` for invalid inputs.
The first checkpoint is a setup record. It contains no independently verified research results.
After manuscript edits, save a new checkpoint only after relevant claim audits and the plan status are updated.
