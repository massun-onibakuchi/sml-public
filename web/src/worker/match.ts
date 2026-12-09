// One live browser match: the native host owns game, clocks, schedule and log; this driver
// supplies time, runs agent jobs and archives changed logs.

import { engineError, type Engine, type HostMatch, type NativeJob } from "./engine.js";

// Shared with `ui/models.py`; names the native `splendor-match-log-v1` schema.
export const LOG_CONTRACT = "sml-match-log-v1";

export interface Job extends NativeJob {
  ended: boolean;
  readonly deadline: number | null;
}

export interface Move {
  choice: number;
  report: string | null;
}

export type Publish = (move: Move, work: number) => void;

// `dispose` runs however the run ended.
export interface Thought {
  run(publish: Publish): Promise<Move | null>;
  dispose(): void;
}

export interface Agent {
  start(job: Job, match: HostMatch, nowMs: number): Thought;
  close(): void;
}

export class Match {
  private job: Job | null = null;
  private cutoff: ReturnType<typeof setTimeout> | undefined;
  private latest: Move | null = null;
  private lastRun: Promise<void> = Promise.resolve();

  // `persist` receives the full, unredacted log after every change.
  constructor(
    private readonly engine: Engine,
    private readonly native: HostMatch,
    private readonly agents: ReadonlyMap<number, Agent>,
    private readonly persist: (gameId: string, log: string) => void,
  ) {
    this.sync();
  }

  get gameId(): string {
    return this.native.gameId();
  }

  start(): void {
    this.native.start(performance.now());
    this.sync();
  }

  pause(): void {
    this.native.pause(performance.now());
    this.sync();
  }

  resume(): void {
    this.native.resume(performance.now());
    this.sync();
  }

  play(key: unknown, revision: unknown): void {
    if (typeof key !== "string" || typeof revision !== "number") throw new Error("a move names its key and revision");
    this.native.play(key, revision, performance.now());
    this.sync();
  }

  analyze(position: unknown): void {
    if (position !== null && (typeof position !== "number" || !Number.isInteger(position) || position < 0)) {
      throw new Error("no such position");
    }
    this.native.analyze(position ?? -1);
    this.sync();
  }

  // Reading state adjudicates an expired turn.
  state(seat: number | null, since: number | null): string {
    const state = this.native.state(seat ?? this.native.defaultPerspective(), since ?? -1, performance.now());
    this.sync();
    return state;
  }

  exportLog(seat: number | null): string {
    return this.native.exportLog(seat ?? this.native.defaultPerspective(), performance.now());
  }

  exportText(seat: number | null): string {
    return this.native.exportText(seat ?? this.native.defaultPerspective(), performance.now());
  }

  // The board stays resumable until its replacement loads; a resumed searcher opens a fresh
  // tree.
  async stop(): Promise<void> {
    this.native.close(performance.now());
    this.sync();
    await this.lastRun;
    for (const agent of this.agents.values()) agent.close();
  }

  dispose(): void {
    this.native.delete();
  }

  private sync(): void {
    const due = this.native.job();
    const running = this.job;
    if (running !== null && (due === null || due.id !== running.id)) {
      running.ended = true;
      clearTimeout(this.cutoff);
      this.latest = null;
      this.job = null;
    }
    if (due !== null && this.job === null) {
      const now = performance.now();
      const cutoff = due.kind === "move" ? this.native.moveDeadline(now) : -1;
      const job: Job = { ...due, ended: false, deadline: cutoff === -1 ? null : cutoff };
      const thought = (this.agents.get(due.seat) as Agent).start(job, this.native, now);
      this.job = job;
      if (job.deadline !== null) this.armCutoff(job, job.deadline);
      this.lastRun = this.lastRun.then(() => this.run(job, thought));
    }
    if (this.native.takeUnsaved()) this.persist(this.native.gameId(), this.native.archiveLog(performance.now()));
  }

  // Never hold the turn open for outstanding inference; only a completed slice selects the
  // move.
  private armCutoff(job: Job, deadline: number): void {
    const left = deadline - performance.now();
    this.cutoff = setTimeout(() => {
      if (this.job !== job) return;
      if (performance.now() < deadline) {
        this.armCutoff(job, deadline);
        return;
      }
      this.playAtCutoff(job, performance.now());
    }, Math.min(2 ** 31 - 1, Math.ceil(Math.max(0, left))));
  }

  private playAtCutoff(job: Job, now: number): void {
    const report = this.latest?.report;
    this.native.playAgent(job.id, this.latest?.choice ?? 0,
      report ? JSON.stringify({ ...JSON.parse(report), search_end: "clock" }) : null, now);
    this.sync();
  }

  private async run(job: Job, thought: Thought): Promise<void> {
    try {
      if (job.ended) return;
      const move = await thought.run((selection, work) => {
        if (this.job !== job || selection.report === null) return;
        // GPU promises or synchronous WASM can resume before the cutoff timer fires.
        if (job.deadline !== null && performance.now() >= job.deadline) return;
        this.latest = selection;
        this.native.publish(job.id, selection.report, work);
      });
      if (this.job !== job) return;
      const now = performance.now();
      if (job.deadline !== null && now >= job.deadline) {
        this.playAtCutoff(job, now);
        return;
      }
      if (job.kind !== "move") {
        this.native.finish(job.id, now);
      } else if (move === null) {
        throw new Error("a move job ended without a selection");
      } else {
        this.native.playAgent(job.id, move.choice, move.report, now);
      }
      this.sync();
    } catch (error) {
      // The match pauses at its current decision.
      this.native.fail(job.id, engineError(this.engine, error).message, performance.now());
      this.sync();
    } finally {
      thought.dispose();
    }
  }
}
