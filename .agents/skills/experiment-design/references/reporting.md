# Experiment reporting

Follow standard scientific reporting practice. Write so an LLM without access to the
originating conversation can understand and carry out the experiment.

Keep authoring work products—delegation briefs, individual agent responses, draft critiques,
and reconciliation notes—in session-local temporary storage, not repository artifacts.
Do not archive them or cite them from the final report.

## Findings

Before closing a report (completed, stopped or invalid), distill its reusable results into
`docs/findings/`, following `python3 .agents/hooks/finding_catalog.py contract`: one note per
mechanism, ineffective and abandoned arms included. Update an existing note in place when the
evidence re-measures its mechanism; supersede it only when the verdict reverses. Write each
`Revisit when` trigger so it holds only in full; agents read a partly met compound trigger as
licence to rerun. List the notes in `distilled_findings`; leave it `[]` only when nothing is
reusable, and say why. A trial or probe abandoned without a report gets a note directly.

Reports may be deleted when they no longer have independent value for future work: their
primary data is preserved and their notes carry the reusable results, or the report states why
there are none. `distilled_findings: []` alone does not establish that.
