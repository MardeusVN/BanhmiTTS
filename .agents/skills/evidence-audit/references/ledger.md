# Claim ledger

The canonical record is `work/claim-ledger.json`.
`work/evidence-map.md` is a readable summary with the same claim IDs, not an independent source of verification.
Preserve other installed skills' artifact formats when required. Link their output from the ledger rather than inventing duplicate truth records.

The root object has `schema_version: 1`, `project_id`, and `claims`.
Each claim has these fields:

| Field | Meaning |
| --- | --- |
| `id` | Stable identifier, such as J-C001 or E-C001 |
| `statement` | Exact assertion and its scope |
| `kind` | result, method, literature, or inference |
| `status` | SUPPORTED, PARTIAL, UNSUPPORTED, CONTRADICTED, NOT_CHECKED, or STALE |
| `manuscript_locations` | Array of `{path, locator}` records, relative to this project |
| `sources` | Array of source records described below |
| `verification` | `{by, checked_at, rationale}`. The reviewer is ai or human. Unchecked claims can use null. |
| `limitations` | Scope limits, contradictory evidence, and unresolved assumptions |
| `calculation` | Optional formula, raw input paths, script, units, aggregation, and output locator |

Each source contains `path`, `sha256`, `locator`, and `kind`.
Local paths are relative to this project. External sources use their primary URL.
Local sources require their exact SHA-256 for a supported claim.
URLs use `sha256: null` and an `accessed_at` date. The script cannot verify online source continuity.
Prefer a permitted local source copy when source continuity matters.
Source kinds are `result`, `protocol`, `literature`, or `author-note`.
An author note can guide intake. It cannot establish a reported measurement by itself.
Record an unavailable source with null hash and `NOT_CHECKED`, not a fabricated hash.

Example of an unresolved claim, for illustration only:

```json
{
  "id": "J-C001",
  "statement": "[Exact candidate result and evaluation scope]",
  "kind": "result",
  "status": "NOT_CHECKED",
  "manuscript_locations": [],
  "sources": [],
  "verification": null,
  "limitations": "Raw observations and evaluation protocol are not supplied."
}
```

Do not insert this illustrative claim into a real ledger automatically.
For a supported result, record its raw result source and protocol source.
For a supported literature claim, record a primary literature source.
For a supported method claim, record a protocol or configuration source.
For an inference, record its premises and reasoning limits in the rationale.

The checker tests schema, project identity, file existence, fingerprints, evidence kinds, and recorded review completeness.
It reports unresolved statuses and an empty ledger without claiming successful scientific verification.
It does not compare prose with sources, validate calculations, resolve URLs, parse all LaTeX, or prove claim coverage.
A recorded AI or human status is an assertion by that reviewer, not a script-generated endorsement.
Bibliography checks still require the citation-management tools, a build, and passage-level review.
