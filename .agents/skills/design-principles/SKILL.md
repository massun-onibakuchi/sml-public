---
name: design-principles
description: Use when choosing between Python and native execution or when changing or reviewing component boundaries, data representations, or artifact reuse.
---

# Architecture and design principles

Apply only the principles relevant to behavior and boundaries affected by the task. Explicit requirements take precedence.

- Parse weak or untrusted input into domain values that retain established guarantees, and reject invalid input before persistence, state changes, or external calls. Domain logic should not consume raw DTOs, JSON, database rows, or broad transport models.
- Trust established producer and framework guarantees. Public module boundaries are not automatically trust boundaries; consumers validate failures introduced by their own operation, persistence, configuration, or artifact composition.
- Test affected producer guarantees, trust boundaries, and public consumer contracts with the smallest technique that proves the required behavior, without duplicating upstream semantic validation.
- Keep a single source of truth for logic; avoid duplicating it across C++ and Python.
- Prefer C++ or an existing native operation when it is likely to reduce end-to-end runtime. Pass native values between stages without converting them to Python objects just for transport. Process bulk data by column or buffer rather than by constructing per-item objects.
- Artifacts and datasets may be stored in Git LFS or GCS when their prospective value justifies the repository cost.
- Keep research and operational judgments with the operator or LLM when they can be made reliably there; encode mechanically decidable integrity checks in code.
- Separate mechanically decidable integrity from research and scientific judgment. Use hashes and schemas to verify integrity or structural compatibility. Treat revisions, lineage, receipts, status markers, and other administrative metadata as evidence, not execution or reuse eligibility, unless exact identity is required for substantive correctness (resume identity, cache identity, holdout membership, seal-to-checkpoint binding). Prefer semantic compatibility over metadata equality.
- Existing bookkeeping or tests do not by themselves establish a product requirement. Tests should enforce substantive behavior and invariants, not merely the presence, freshness, or equality of receipts, markers, revisions, lineage IDs, or administrative digests unless those values are themselves required for substantive correctness.
- Invalidate or recompute only the smallest downstream dependency cone whose substantive semantics changed. Reuse unaffected observations and derivatives when their contracts remain valid; provenance-only or administrative metadata changes must not cause broader invalidation.
- For throughput work, overlap useful CPU, GPU, and I/O stages where this reduces wall time. Improve utilization before adding hardware; choose pipelining, prefetching, or buffering to address the actual bottleneck.
