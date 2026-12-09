// Types for the WebAssembly engine (`web/engine/bindings.cpp`).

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

// Detached: searchable after the match moves on.
export type SearchRoot = Deletable;

export interface NativeJob {
  id: number;
  kind: "move" | "ponder" | "review";
  seat: number;
}

/** `splendor::play::Match`. Times are `performance.now()` ms; JSON crosses as text. */
export interface HostMatch extends Deletable {
  start(nowMs: number): void;
  pause(nowMs: number): void;
  resume(nowMs: number): void;
  close(nowMs: number): void;
  play(key: string, revision: number, nowMs: number): void;
  /** Negative stops the analysis. */
  analyze(position: number): void;
  job(): NativeJob | null;
  /** Negative for a bank clock. */
  moveDeadline(nowMs: number): number;
  jobRoot(): SearchRoot;
  /** Owned; null when finished. */
  root(): SearchRoot | null;
  publish(job: number, report: string, simulations: number): void;
  finish(job: number, nowMs: number): void;
  playAgent(job: number, choice: number, report: string | null, nowMs: number): void;
  fail(job: number, error: string, nowMs: number): void;
  /** `since` (negative for none) may skip the unchanged. */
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
  /** The timer, if any, must outlive the slice. */
  beginPlay(root: SearchRoot, searchBytes: number, timer: TurnTimer | null): void;
  playEnd(): "" | "memory" | "clock" | "resolved" | "counter";
  searchBytes(): number;
  stop(): void;
  running(): boolean;
  summary(seat: number): string;
  completedSimulations(): number;
  rootVisits(): number;
  /** An index into the root's legal choices. */
  selectedIndex(): number;
}

export interface EatSearchDriver extends SearchDriver {
  inputs(): Record<string, OrtFeed>;
  supply(policyLogits: Float32Array, wdlLogits: Float32Array): void;
}

export interface NativeActor extends Deletable {
  advance(driver: SearchDriver, milliseconds: number): void;
}

/** `cppsml::TurnTimer`, built when the decision's search starts. */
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
  /** `search` and `belief` are JSON text; `seat` is the searching agent's. */
  SearchDriver: new (maxGamePlies: number, search: string, belief: string, seat: number, leafBatch: number) => SearchDriver;
  EatSearchDriver: new (
    maxGamePlies: number, law: PolicyLaw, search: string, belief: string, seat: number, leafBatch: number,
  ) => EatSearchDriver;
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

export function loadEngine(base: string): Promise<Engine> {
  return createEngine({ locateFile: (file: string) => new URL(file, base).href }) as Promise<Engine>;
}

// Other errors pass through.
export function engineError(engine: Engine, error: unknown): Error {
  if (error instanceof Error) return error;
  try {
    return new Error(engine.getExceptionMessage(error)[1]);
  } catch {
    return new Error(String(error));
  }
}
