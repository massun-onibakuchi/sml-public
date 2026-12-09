---
title: Browser Play
description: Public, install-free browser play running the native engine and model on the player's device.
date: 2026-11-11
status: active
tags: [specs, game, web]
---

# Browser play

## Scope

Browser play runs the shared [LAPIS board](versus.md), with humans, EAT and NNUE actors
in any seats, without accounts, on the
[practical-play host](../../extern/splendor-game/docs/specs/play.md) compiled to
WebAssembly. Games stay on the player's device: the site sends no game data to any server.

`web/` depends on the native engine (`extern/splendor-game`), native `cppsml`, `ui/static`
and model artifacts, never the reverse. Build/deployment details belong to `web/`.
Player-facing controls use actor labels and a persistent whose-turn banner; search/backend
controls stay in Advanced settings.

## One engine, one board

- Engine rules, the match host, and cppsml's features, search, report shaping and turn
  timer are native code compiled to WebAssembly; the browser has no second implementation
  of any of them. `web/engine` only binds them; the worker supplies time, runs scheduled
  searches and stores logs.
- `ui/static` is the only board; its transport seam (`transport.js`) is the localhost
  server's JSON API. The browser substitutes a Web Worker answering the same paths and
  shapes, so behavior, revisions, perspectives and analysis visibility are the host's. Its
  table seam (`table3d.js`) is empty on localhost; the browser supplies its
  [3D table](#table).
- Both surfaces write `sml-match-log-v1` logs, and each restarts the other's, regenerating
  every step.

## Model and search

Each agent seat drives the same cooperative native search as localhost
([agent search](versus.md#agent-search)), under its family's operator. The driver yields
pending rows, its belief's hypotheses of other seats' choices first and then search leaves,
and receives logits over their legal choices and seat-indexed utilities.
Stop drains pending leaves until the root is ready only if a result is still needed.
A superseded job requests no more evaluations; an evaluation failure discards the tree.
At the per-turn deadline, play the latest selection published for this decision before
the deadline. If none is available, play the first legal choice without a search report.
An already submitted evaluation can finish, but it cannot change the move.

- **EAT:** pack the pending leaves for one asynchronous ONNX Runtime Web call and decode
  its scores under the graph's [policy law](model-training.md#policy-law), using the same
  native feature and decoding code as synchronous EAT inference.
- **NNUE:** the canonical [integer evaluator](nnue.md#actor) evaluates and supplies whole
  rounds inside WebAssembly. No rows, logits or utilities cross into JavaScript. Return
  periodically to service worker commands without ending the search.

Stage the actors of both [browser targets](versus.md#actors). Before loading a selected
actor, verify the byte count and SHA-256 of its graph or of **both** weights files.
Seats playing one actor on the same backend share the loaded model, never the tree.
Logs name the original published payload, not its runtime, label or staged paths.

In practical play, **bytes limit retention, the clock limits thinking**. Divide the
match's search-byte allowance equally among the agents (including pondering and review);
a human's sole opponent gets the whole allowance. The worker chooses the allowance
from the optional device-memory hint, with a modest fallback and room outside the
search for the model, board, ORT, and allocator growth. Log the actual match allowance.
This is a soft limit on outstanding ordinary C++ allocations made on behalf of a
seat, not a promise about RSS, free device RAM, or the WASM linear-memory high-water mark.

Keep the ordinary public tree, private entries and proof semantics intact. At pressure,
finish required root coverage and in-flight work, return the selection and stop the
job. Do not reset-and-repeat or fabricate visits. A later root releases unreachable
storage and can search again. Allocation during proof, inference or result construction
can exceed the allowance before a ready boundary. Log the seat charge and why a job
stopped, under the report's usual visibility rules. Fixed-work benchmarks may still
request an explicit visit limit; it is not the board's resource setting.
Leaf batching depends on the execution path:

- NNUE: 1. Only an EAT seat loads ONNX Runtime, using its selected backend.
- EAT WebAssembly CPU: 1. Parallelize within each leaf rather than increasing
  pending-leaf memory on phones.
- EAT WebGPU: 16. Call cost barely depends on rows, so throughput grows with leaves per call.

EAT CPU inference uses shared-memory threads when cross-origin isolation and browser
support permit. Use at most half the reported logical processors (rounded down),
at least one thread and no more than four; a reported device-memory hint of 4 GiB or
less caps this at two. Missing processor information, unavailable shared memory or
non-isolated hosting uses one thread. Missing memory information does not disable
threading. ORT may reduce the count to one when WebAssembly threads are unsupported.
Keep the board outside the inference worker and retain cooperative command handling;
do not consume every reported core or replicate the search tree to obtain parallelism.

Automatic EAT backend selection uses the CPU: WebGPU speed varies by device. The backend
preference applies to the next match and chooses the default AI seat (the browser WebGPU
target's when WebGPU is preferred); its conditions record leaf batches by model family.
EAT backends share the actor identity: evaluations agree within float32 tolerance and searches differ only by
leaf batch. Custom Game defaults to pondering and analysis off. Quick Game is
[assisted](versus.md#views).

## Table

The board's table (nobles, market, decks, bank and every seat's holdings) is drawn in 3D by
default, with the 2D board as its fallback. Both draw the one table model of
[table.js](../../ui/static/table.js) and act only through the board's own composition, so
choices, revisions, perspectives and logs do not depend on the view. Colors follow
[board colors](board-colors.md).

- three.js draws the table. three-live compiles its pieces at build time from procedural
  Three.js ([web/pieces](../../web/pieces)) into one GLB, validating its quotas; the table
  colors them from the palette. The library and every asset are served from the site. The
  three-live runtime is not used: its sandboxed compiler needs blob workers and `Function`,
  which the site's policy forbids, and its viewer cannot move a game's pieces.
- The 2D board shows when the player chooses it (a topbar switch, stored with the
  preferences), when the browser has no WebGL 2 without a major performance caveat (software
  rendering), when the 3D table fails to start, or when its GPU context is lost. A switch
  takes effect at once and keeps the game.
- Cards reserved from the market are face up. Cards reserved from a deck rest face down,
  including in the near seat when watching two AIs. Only the human viewing their own hand
  can turn one over; selecting it again, selecting elsewhere, pressing Escape or a new
  decision turns it back.
- During the human's main action, selecting a card opens its Buy/Reserve menu. Outside that
  action the owner can still turn over a blind reserve, without a menu.
- Analysis that used a seat's blind card stays hidden from the other seat and from
  spectators until the game ends.
- On the 3D cards, the price is in the lower-left corner, each required count inside its
  gem; the bonus is in the top band.
- The table shares the device with the search and must not measurably slow it: AI-against-AI
  search throughput, where every move animates, stays within run-to-run noise of the 2D
  board's. The search runs in its worker on its own threads; the table renders on the page's
  main thread and only while something moves (an idle table draws no frames), at most 30
  frames per second while an agent searches, nothing while off screen, with the low-power GPU
  preference and a device pixel ratio of at most 2 (1.5 with at most 4 GiB or 4 cores, which
  also halve the shadow map). three.js loads only when the 3D table is shown.
- Pieces keep their identity, so moves travel: chips fly between bank and hands, cards slide
  and flip off their decks, nobles walk to their host. Pending takes and returns hover over the
  shown seat's stacks until confirmed; touching a hovering chip undoes it (a taken one goes
  back to the bank, one given back is kept), an undoable draft step that keeps the other
  choices. With reduced motion, pieces cut to their places.
- On a wide table the draft's confirmation sits inside the table beside the shown seat's
  holdings: fully in view, covering no piece, without shrinking the table. A phone confirms
  from the composer.
- Every piece a player can act on or read has a DOM element over its projection, carrying the
  2D board's names and labels, so keyboard, screen readers and tests act through the board's
  callbacks. Touch answers with motion. A switch in the corner of the 3D table controls
  sound and vibration (where supported); its setting persists.

## Storage

IndexedDB holds every started game's full, unredacted log (the archive and restart source)
and the player's preferences. Logs of an earlier schema stay stored and list as
unreadable. Clearing site data loses them.

## Trust boundary

The complete world and analysis live on the player's device. UI redaction cannot stop
a player inspecting memory; native replay proves legality, not human provenance or
unassisted play. Browser games are not trusted competitive evaluation.

## Hosting

The site is static assets only. Serve `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp` on documents and worker assets. The CPU
runtime's standalone module and WASM must come from the same pinned build; host the
module on the same origin so its pthreads work with `worker-src 'self'`, without
blob workers or JavaScript eval.

The WebGPU runtime also comes from the pinned build and stays on the same origin.
Serve its WASM as a gzip asset that the browser decompresses on first WebGPU use.
The site cannot be framed. Deployment settings belong to [web configuration](../../web/wrangler.toml);
build and bundling commands belong to the [web guide](../../web/README.md).
