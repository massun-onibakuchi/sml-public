// One seat's open-ended search; the worker owns cancellation, scheduling and publication.

import { engineError, type Engine, type HostMatch, type SearchRoot, type TurnTimer } from "./engine.js";
import type { OpenActor, ActorSearch } from "./actors.js";
import type { Agent, Job, Move, Publish, Thought } from "./match.js";

const SLICE_MS = 250;

interface Slice {
  summary: string;
  completedSimulations: number;
  finished: boolean;
  selectedIndex: number;
}

// Yield to the message queue this often: resolved inference promises run as microtasks and
// would starve polls.
const YIELD_MS = 12;

const channel = new MessageChannel();
const yielders: (() => void)[] = [];
channel.port1.onmessage = () => yielders.shift()?.();

function nextTask(): Promise<void> {
  const { promise, resolve } = Promise.withResolvers<void>();
  yielders.push(resolve);
  channel.port2.postMessage(null);
  return promise;
}

export class Searcher implements Agent {
  private search: ActorSearch | null = null;
  private busy = false;

  constructor(
    private readonly engine: Engine,
    private readonly actor: OpenActor,
    private readonly maxGamePlies: number,
    private readonly seat: number,
    private readonly searchBytes: number,
  ) {}

  // Draining the previous job spends this agent's time.
  start(job: Job, match: HostMatch, nowMs: number): Thought {
    const root = match.jobRoot();
    const timer = job.kind === "move" ? new this.engine.TurnTimer(match, nowMs) : null;
    return {
      run: (publish) => this.think(job, root, timer, publish),
      dispose: () => {
        root.delete();
        timer?.delete();
      },
    };
  }

  close(): void {
    this.search?.driver.delete();
    this.search = null;
  }

  // The first slice ends once the root is ready, so a selection publishes early.
  private async think(job: Job, root: SearchRoot, timer: TurnTimer | null, publish: Publish): Promise<Move | null> {
    let sliceMs = 0;
    for (;;) {
      const slice = await this.slice(root, job, timer, performance.now() + sliceMs);
      if (!slice || halted(job)) return null;
      const move = { choice: slice.selectedIndex, report: slice.summary };
      publish(move, slice.completedSimulations);
      if (slice.finished) return job.kind === "move" ? move : null;
      await nextTask();
      sliceMs = SLICE_MS;
    }
  }

  // Keeps its tree for the next slice. A halted job requests no further evaluation; a root
  // still needing one is discarded.
  private async slice(root: SearchRoot, job: Job, timer: TurnTimer | null, sliceEnd: number): Promise<Slice | null> {
    if (this.busy) throw new Error("one search runs at a time");
    this.busy = true;
    try {
      if (halted(job)) return null;
      const { driver, advance, synchronous } = this.search ??= this.actor.open(this.maxGamePlies, this.seat);
      driver.beginPlay(root, this.searchBytes, timer);
      let yielded = performance.now();
      const stopDue = () => halted(job) || performance.now() >= sliceEnd;
      // Between evaluation and supply, so a due stop can still complete the root.
      const settle = async () => {
        if (performance.now() - yielded >= YIELD_MS) {
          await nextTask();
          yielded = performance.now();
        }
        if (stopDue()) driver.stop();
      };
      while (driver.running()) {
        if (halted(job)) {
          this.close();
          return null;
        }
        if (stopDue()) driver.stop();
        await advance(YIELD_MS, settle);
        if (synchronous && driver.running() && performance.now() - yielded >= YIELD_MS) {
          await nextTask();
          yielded = performance.now();
        }
      }
      if (halted(job)) return null; // Keep the tree; skip the stale report.
      const end = driver.playEnd();
      const report = JSON.parse(driver.summary(job.seat));
      report.search_bytes = driver.searchBytes();
      if (end) report.search_end = end;
      return {
        summary: JSON.stringify(report),
        completedSimulations: driver.completedSimulations(),
        finished: end !== "",
        selectedIndex: driver.selectedIndex(),
      };
    } catch (error) {
      const failure = engineError(this.engine, error);
      // Failed evaluations abandon pending leaves: neither the tree nor memo may be reused.
      this.close();
      throw failure;
    } finally {
      this.busy = false;
    }
  }
}

function halted(job: Job): boolean {
  return job.ended || (job.deadline !== null && performance.now() >= job.deadline);
}
