// One live match in the browser: the native match host (`splendor::play::Match`, the one the
// localhost server drives) and the asynchronous jobs of its agent seats. The native host
// owns the game, clocks, turn order, the agents' schedule, analysis visibility, the log and
// its replay; this driver supplies time, runs each scheduled job on its seat's agent and
// hands every changed log to the archive. The worker's event loop stands in for the
// server's threads and lock.

import { engineError, type Engine, type HostMatch, type NativeJob } from "./engine.js";

// The name browser logs are archived and restored under: the localhost board's
// (`ui/models.py`), for the native `splendor-match-log-v1` schema.
export const LOG_CONTRACT = "sml-match-log-v1";

// The agent protocol of `splendor_play` (`agents.py`).
export interface Job extends NativeJob {
  ended: boolean;
  expired: boolean;
}

// `choice` indexes the legal choices of the job's decision.
export interface Move {
  choice: number;
  report: string | null;
}

export type Publish = (move: Move, work: number) => void;

// `dispose` releases what `start` took, however the run ended.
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

  // `agents` holds each agent seat's own agent; `persist` receives the full, unredacted log
  // after every change of a started match.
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

  // Analyze one reviewed position of a finished game; `null` stops the analysis.
  analyze(position: unknown): void {
    if (position !== null && (typeof position !== "number" || !Number.isInteger(position) || position < 0)) {
      throw new Error("no such position");
    }
    this.native.analyze(position ?? -1);
    this.sync();
  }

  // The board's state JSON for `seat` (the match's default when null); an unchanged
  // version yields only the moving parts. Reading it adjudicates an expired turn.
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

  // Stop any job and wait for it, so no evaluation outlives the match; then release the
  // native match and the agents' state, which wasm memory does not collect.
  async close(): Promise<void> {
    this.native.close(performance.now());
    this.sync();
    await this.lastRun;
    this.native.delete();
    for (const agent of this.agents.values()) agent.close();
  }

  // Align the running job with the native schedule; archive a changed log.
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
      const job: Job = { ...due, ended: false, expired: false };
      const thought = (this.agents.get(due.seat) as Agent).start(job, this.native, performance.now());
      this.job = job;
      if (job.kind === "move") {
        const deadline = this.native.moveDeadline(performance.now());
        if (deadline !== -1) this.armCutoff(job, deadline);
      }
      this.lastRun = this.lastRun.then(() => this.run(job, thought));
    }
    if (this.native.takeUnsaved()) this.persist(this.native.gameId(), this.native.archiveLog(performance.now()));
  }

  // Do not hold the board's turn open for an outstanding inference. Jobs still drain in
  // order, but only a completed slice of this decision can select its move.
  private armCutoff(job: Job, deadline: number): void {
    const left = deadline - performance.now();
    this.cutoff = setTimeout(() => {
      if (this.job !== job) return;
      if (performance.now() < deadline) {
        this.armCutoff(job, deadline);
        return;
      }
      job.expired = true;
      const report = this.latest?.report;
      this.native.playAgent(job.id, this.latest?.choice ?? 0,
        report ? JSON.stringify({ ...JSON.parse(report), search_end: "clock" }) : null, performance.now());
      this.sync();
    }, Math.min(2 ** 31 - 1, Math.ceil(Math.max(0, left))));
  }

  private async run(job: Job, thought: Thought): Promise<void> {
    try {
      if (job.ended) return;
      const move = await thought.run((selection, work) => {
        if (this.job !== job || selection.report === null) return;
        this.latest = selection;
        this.native.publish(job.id, selection.report, work);
      });
      if (this.job !== job) return;
      if (job.kind !== "move") {
        this.native.finish(job.id, performance.now());
      } else if (move === null) {
        throw new Error("a move job ended without a selection");
      } else {
        this.native.playAgent(job.id, move.choice, move.report, performance.now());
      }
      this.sync();
    } catch (error) {
      // Any failure surfaces on the board; the match pauses at its current decision.
      this.native.fail(job.id, engineError(this.engine, error).message, performance.now());
      this.sync();
    } finally {
      thought.dispose();
    }
  }
}
