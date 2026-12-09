# AGENTS.md

## Environment

- Run Python through `uv`: `uv run pytest`, `uv run python -m …`.
- Use `README.md` for dependency setup and native build/test commands.
- When using a shared machine, set `CMAKE_BUILD_PARALLEL_LEVEL` below its core count;
  it bounds native builds and the ones `uv sync` runs.
- While `cppsml/` or the bindings are mid-edit, use `uv run --no-sync`: plain `uv run`
  rebuilds the extension and fails.
- Use `docs/remote-compute.md` when choosing hosts for GPU/CPU work.

## Design stance

- **End-state-first.** Implement and document the target state as if it had always existed.
  No compatibility shims, deprecation paths, or legacy-only code paths unless explicitly
  requested.
- **Long-term product aim:** Develop a Splendor player capable of reaching the top 5% on
  Board Game Arena. This guides research priorities; it does not prescribe the objective or
  success criterion of each study.
- **Production targets.** Native GPU first, browser second, native CPU-only third. Models may differ by target.
- **Research scope.** Stay within the chosen target and objective; default to native GPU.
- **Engine ownership.** Develop and maintain `extern/splendor-game` as our own code.
  Put changes to the engine or its play host there.
- **Small surfaces.** Modules are private by default, organized
  around one business capability. No test-only helpers on a public API.
- **Design for known extensions.** Only 2-player games are
  supported today; 3–4 players are planned. Shape today's design around that known
  change, accepting upfront abstractions where they reduce foreseeable rework or
  interface churn.

## Docs

- `docs/specs/` — normative contracts, one per subsystem.
- `docs/research/<slug>.md` — supporting research.
- `docs/reports/<date>-<slug>.md` — investigations and audits.
- `docs/findings/<subsystem>-<slug>.md` — one verdict per mechanism tried, dead ends included;
  query `python3 .agents/hooks/finding_catalog.py` before proposing an experiment or design.

Unless asked for a specific doc change, add or edit Markdown (other than friction logs),
reports, or artifacts only to repair a statement your change made false, or as the
experiment-design skill requires. Repair by deleting the statement unless it states an
intended contract; then update it in place.

## Working agreement

- Built-in subagents are limited to review, web research, or context-heavy task.
- Log papercuts and friction (tooling, docs, chores, conventions) as you hit them with `frog log`.
  Run `frog list` first to see what is already known. Do not add global, system, or internal friction.
- Split work when a non-mechanical change would exceed roughly 2,000 changed lines, or 1,000
  lines of complex logic excluding tests. Split along real dependencies, not line counts.
- Keep root tests product-focused; place artifact- or experiment-specific tests with the owning experiment or component.
