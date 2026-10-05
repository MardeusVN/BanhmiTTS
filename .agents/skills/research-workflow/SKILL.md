---
name: research-workflow
description: Plan and execute evidence-based LaTeX research writing, from intake through review and handoff. Use for a manuscript workflow or its next phase.
---

# Research workflow

Read `RESEARCH_PROJECT.json` in the selected project. Keep the two manuscripts independent.
Read `docs/WRITING_CONTEXT.md` before the first substantive manuscript task in a session.
For a resumed session, use `research-compact` before factual edits.
Select the requested phase. Do not restart completed phases without a concrete reason.

| Phase | Action and durable output | Exit condition |
| --- | --- | --- |
| intake | Locate supplied notes and results. Record scope and questions in `work/missing-information.md`. | Inputs and unavailable sources are distinguished. |
| brainstorm | Clarify the research question, contribution candidates, and alternatives with `scientific-critical-thinking`. | Proposals remain separate from findings. Skip broad ideation when results already exist. |
| evidence | Use `evidence-audit` for candidate claims. Maintain `work/claim-ledger.json`. | Each planned factual claim has evidence or an explicit limitation. |
| plan | Write `work/writing-plan.md`: sections, claim IDs, dependencies, deliverables, and acceptance checks. | The next writing unit has sufficient evidence. Other units can remain blocked. |
| write / cook | Use `scientific-writing` for one planned section. Use literature, statistics, or figures skills only for relevant work. | The section uses scoped claims, real citations, and reproducible numbers. Missing evidence stays in LaTeX TODO comments. |
| audit | Use `evidence-audit` on the actual text, including abstract, captions, tables, and conclusions. | Unsupported assertions are removed, narrowed, or withheld. Review changed claim IDs after each revision. |
| review | Use `peer-review` for reasoning, comparisons, confounders, and completeness. Resolve material findings in `work/review.md`. | Scientific objections receive evidence or a documented limitation. |
| finalize | Use `venue-templates` with current official instructions or the supplied university rubric. Build and inspect the PDF. | Text, figures, citations, sources, declarations, and review records form a reviewable package. |

Missing evidence blocks the dependent claim, not all useful work.
Ask focused questions with the affected claim and a useful answer format.
Do not invent experiments to complete the plan.

At a meaningful milestone, save a checkpoint with `research-compact`.
Finish with the files changed, checks performed, unresolved issues, and the next concrete action.
Distinguish a section draft, an AI-reviewed manuscript, an author-approved package, and a submitted manuscript.
Only the human author can approve scientific conclusions and submission.
No phase authorizes automatic submission or external messaging.
