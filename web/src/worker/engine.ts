// The native engine compiled to WebAssembly (`web/engine/bindings.cpp`); the build aliases
// `sml-engine` to the Emscripten output.

import createEngine from "sml-engine";
import type { PolicyLaw } from "./types.js";

export interface OrtFeed {
  type: "float32" | "bool" | "int64";
  data: Float32Array | Uint8Array | BigInt64Array;
  dims: number[];
}

interface Deletable {
  delete(): void;
}

// A detached copy of one decision, searchable after the match moves on.
export type SearchRoot = Deletable;

/** The job a match's host should run (`splendor::play::Job`). */
export interface NativeJob {
  id: number;
  kind: "move" | "ponder" | "review";
  seat: number;
}

/**
 * One match between seats of any kind (`splendor::play::Match`), the same native host the
 * localhost server drives. Times are `performance.now()` milliseconds; JSON crosses as text.
 */
export interface HostMatch extends Deletable {
  start(nowMs: number): void;
  pause(nowMs: number): void;
  resume(nowMs: number): void;
  close(nowMs: number): void;
  play(key: string, revision: number, nowMs: number): void;
  /** A finished game's reviewed position; a negative one stops the analysis. */
  analyze(position: number): void;
  job(): NativeJob | null;
  /** Per-turn move deadline on the worker clock; negative for a bank. */
  moveDeadline(nowMs: number): number;
  jobRoot(): SearchRoot;
  root(): SearchRoot;
  publish(job: number, report: string, simulations: number): void;
  finish(job: number, nowMs: number): void;
  playAgent(job: number, choice: number, report: string | null, nowMs: number): void;
  fail(job: number, error: string, nowMs: number): void;
  /** The board's state JSON for `seat`; `since` (negative for none) may skip the unchanged. */
  state(seat: number, since: number, nowMs: number): string;
  exportLog(seat: number, nowMs: number): string;
  exportText(seat: number, nowMs: number): string;
  archiveLog(nowMs: number): string;
  takeUnsaved(): boolean;
  gameId(): string;
  defaultPerspective(): number;
  seats(): { kind: "human" | "agent"; identity: string }[];
}

export interface SearchDriver extends Deletable {
  begin(root: SearchRoot, rootVisitLimit: number): void;
  /** Clock/allocator-limited play. The timer, if any, must outlive the slice. */
  beginPlay(root: SearchRoot, searchBytes: number, timer: TurnTimer | null): void;
  playEnd(): "" | "memory" | "clock" | "resolved" | "counter";
  searchBytes(): number;
  stop(): void;
  running(): boolean;
  /** The completed search's report for display in `seat`'s perspective, as JSON text. */
  summary(seat: number): string;
  completedSimulations(): number;
  rootVisits(): number;
  /** The completed search's move: an index into its root's legal choices. */
  selectedIndex(): number;
}

export interface EatSearchDriver extends SearchDriver {
  inputs(): Record<string, OrtFeed>;
  supply(policyLogits: Float32Array, wdlLogits: Float32Array): void;
}

export interface NativeActor extends Deletable {
  advance(driver: SearchDriver, milliseconds: number): void;
}

/**
 * One clocked agent decision's native search limit (`cppsml::TurnTimer`), built from the
 * match's running clock when the decision's search starts; it serves every slice over it.
 */
export type TurnTimer = Deletable;

export interface Contracts {
  game: string;
  catalog: string;
  catalog_sha256: string;
  staged_action: string;
  feature: string;
  onnx_interface: string;
  puct: string;
}

export interface Engine {
  HostMatch: {
    create(host: string, settings: string, unixMs: number): HostMatch;
    restore(host: string, log: string, nowMs: number): HostMatch;
  };
  /** `search` is the resolved search's JSON text (`cppsml::parse_search_config`). */
  SearchDriver: new (maxGamePlies: number, search: string, leafBatch: number) => SearchDriver;
  EatSearchDriver: new (maxGamePlies: number, law: PolicyLaw, search: string, leafBatch: number) => EatSearchDriver;
  NnueActor: new (valuePath: string, policyPath: string, identity: string) => NativeActor;
  FS: {
    writeFile(path: string, bytes: Uint8Array, options: { canOwn: boolean }): void;
    unlink(path: string): void;
  };
  TurnTimer: new (match: HostMatch, nowMs: number) => TurnTimer;
  contracts(): Contracts;
  catalogView(): string;
  logSummary(log: string, logContract: string): string;
  archiveRecords(summaries: string): string;
  boundGraph(graph: Uint8Array): Uint8Array;
  getExceptionMessage(error: unknown): [string, string];
  HEAP8: Int8Array;
}

// `base` is where the engine's `.wasm` is served.
export function loadEngine(base: string): Promise<Engine> {
  // The factory is untyped Emscripten output; `Engine` is what bindings.cpp registers.
  return createEngine({ locateFile: (file: string) => new URL(file, base).href }) as Promise<Engine>;
}

// A native exception's message; other errors pass through.
export function engineError(engine: Engine, error: unknown): Error {
  if (error instanceof Error) return error;
  try {
    return new Error(engine.getExceptionMessage(error)[1]);
  } catch {
    return new Error(String(error));
  }
}
