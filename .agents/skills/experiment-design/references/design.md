# Experiment design

Follow standard scientific practice when designing experiments.

## Prior findings

Before fixing hypotheses, arms or gates, consult `docs/findings/` (see its `AGENTS.md`). Do not
rerun an ineffective finding without new discriminating evidence or a `Revisit when` trigger
that holds in full, and name which. When prior evidence makes the requested study a likely dead
end, say so before designing it. List in the report's `reviewed_findings` only the notes that
changed a decision, and state how the design treats each (avoids, adopts or re-tests) rather
than restating it.

For each experiment stage that proceeds, choose a sample size sufficient to resolve its
intended decision under expected variance.

## Experiment records

When experiment decisions or intermediate state must remain interpretable across execution,
create and preferably commit a working `docs/reports/<date>-<slug>.md` before relevant
outcomes exist.

Store experiment inputs, outputs, and supporting evidence under
`artifacts/experiments/<stable-subject>/<date>-<slug>/`. Record their locations and roles in
the experiment report. Do not add hashes, lineage IDs, receipts, seals, or other identity
metadata solely to make artifact interpretation or reuse mechanically decidable.

## Recovery

Before costly execution, decide how much progress may be lost to interruption. Persist enough
state to recover within that loss bound, choosing a save cadence justified by recomputation
cost and preservation overhead.
