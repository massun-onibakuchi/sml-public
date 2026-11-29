---
title: Board Play
description: The LAPIS board: published actors in any seats, agent search and time allocation over the native practical-play host.
date: 2026-11-14
status: active
tags: [specs, game, evaluation]
---

# Board play

## Scope

`uv run python -m ui` serves the LAPIS board, whose seats are any mix of humans and
published actors of either model family ([actors](experiment-system.md#actors)). The
[practical-play host](../../extern/splendor-game/docs/specs/play.md) owns every
match rule: turns, clocks, the agents' search schedule, submissions, perspectives,
redaction, logs, archive, restart and serving. `ui/` is checkout-only and composes that
host with this repository's [setup and actors](../../ui/models.py),
[actor agent](../../ui/search.py) and [board](../../ui/static). This contract owns only what
the composition adds; [browser play](web.md) shares it.

- Agents play cppsml's two-seat games, so a board seats two players.
- LAPIS logs from either surface are `sml-match-log-v1`, naming the host's
  `splendor-match-log-v1` schema; a new schema requires a new name.

## Actors

[ui/versus.json](../../ui/versus.json) supplies rules, search and pinned actors to both
surfaces. Resolve actor paths relative to setup and verify payload digests. The last
configured actor is the default AI seat. Labels are display-only; actor identity, game IDs
and archive records use the actor's payload digest, never labels or paths. Each agent seat
has its own search and retained tree, also when two seats play one actor. Both boards
offer every configured actor.

## Views

URL-hash views: start (`#/`, default), board (`#/play`), About (`#/about`).

- Start offers Quick Game and Custom Game. Quick Game starts at once: a human against the
  default actor in random seats, random seed, analysis on, the per-turn clock, other
  settings at the dialog's defaults. Custom Game opens the dialog, which sets each seat to
  a human or an offered actor.
- The board shows one seat's knowledge: the first human's (seat 0 without humans), and
  the acting human's whenever a human acts, so humans sharing a screen each play from
  their own hand. A board without a match opens the dialog; dismissing it without one
  returns to start.
- The board draws its table through [table.js](../../ui/static/table.js): one model of the
  shown position and draft, drawn as the 2D table or by a table view a surface installs
  (browser play's [3D table](web.md#table)). A view acts only through the board's
  composition; the localhost board draws the 2D table.
- A card move (a buy with a given payment, or a reservation) plays when chosen from the
  card's menu, which a click opens and which lists every legal payment separately. Takes,
  returns and noble choices are drafted, then confirmed.
- About explains the AI to developers without assuming repository access. Cite measurements
  and identify the actor and host they describe.

## Agent search

Use the setup's clean deterministic PUCT with reuse enabled and
[open-ended invocations](search.md#open-ended-invocations). Budget is measured time, not
simulations: results are not comparable to fixed-budget arena evidence. Optional pondering
searches a human's current decision and re-roots through the actual choice. The
[leaf batch](search.md#leaf-batches) is the setup's `leaf_batch` on the localhost board and
per model family and backend in [browser play](web.md#model-and-search). The log records
search and leaf batching as the match's conditions.

To bound retained trees even during untimed pondering, localhost caps aggregate root visits;
[browser play](web.md#model-and-search) limits memory per agent seat instead.
Live reports never change cumulative selection; they carry values in the
searching seat's perspective and the most-visited choices with display text, shaped
natively for both surfaces. The move is the search's selection, bound to its job by the
[host](../../extern/splendor-game/docs/specs/play.md#seats-and-agents); a report's
`selected_key` is never a command.

## Time allocation

Boards show every seat's remaining time under a bank clock.

A native turn timer allocates time for agent moves on both boards and in
[time-controlled arenas](experiment-system.md#time-controlled-arenas): one implementation
and one default allocation ([turn_timer.hpp](../../cppsml/include/cppsml/search/turn_timer.hpp)
owns its values). It is built when a decision's search starts, from the clock, and reads
the search's own progress between rounds. [Browser play](web.md#model-and-search)
also schedules the per-turn move on the match clock when inference is outstanding.
The default spreads the bank without early settling or extensions. Arena requests may
opt into adaptive stopping and extensions; both boards use the conservative default.

- **Soft budget.** A bank turn's budget is a share of its starting bank, divided over
  expected remaining turns with a floor, leaving time for later turns. Under a per-turn
  clock the budget is the allowance. A turn's MAIN and CLEANUP share one budget; a search
  whose budget is spent still completes minimum root readiness. In-flight work and final
  verification may finish after the allocation, so the match clock remains authoritative.
- A resolved root ends its search at once, independently of settling.
- **Optional settle.** When enabled, a visit-selecting root may end early when the leader's
  visit margin exceeds projected remaining visits plus work already in flight. The
  projection uses measured search rates; it is a heuristic, not a guarantee that further
  search cannot change the move. Saved time stays in the bank.
- **Optional extend.** When enabled, past the soft budget a MAIN root searches on while
  a supported choice is valued above its most-visited one, to a bounded multiple of the
  budget and share of the bank; under a per-turn clock it never extends.
- Roots that do not select by visits neither settle by visit margin nor extend. A root
  under the [CLEANUP allocation](search.md#cleanup-allocation) selects by value; it stops
  at its budget or when resolved.
- The timer serves every slice of a decision's search and counts their work once. A
  search restarted after a pause gets a new timer from the clock, which holds the turn's
  use so far.

## Evaluation

Plot one line per searching seat, not per model. Use the same win axis for both lines
and search details: P1 in AI-vs-AI, the human in assisted play. Each line samples
only that seat's visible searches, not simultaneous evaluations of the same position.

Use the final move value or last pre-commit ponder value, plus the pending live search.
Mark only each line's latest sample and any sample at the selected decision; never
carry a value forward in review. Compute a move reaction from the mover's perspective
only when the same seat evaluated both adjacent decisions.
