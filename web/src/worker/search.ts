// One seat's open-ended search. Its actor advances pending evaluation rounds; the worker
// owns cancellation, cooperative scheduling and publication for either family.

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

// A slice gives the worker's message queue a turn at least this often, so state polls and
// commands are answered while the model thinks. A resolved inference promise continues on
// the microtask queue and would otherwise starve them.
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
    private readonly config: object,
    private readonly searchBytes: number,
  ) {}

  // The timer runs from now, so draining the previous job spends the agent's time.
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

  // Searches in slices until the job ends, its timer ends the search or the tree is full;
  // a move returns the last slice's selection and report.
  private async think(job: Job, root: SearchRoot, timer: TurnTimer | null, publish: Publish): Promise<Move | null> {
    for (;;) {
      const sliceEnd = performance.now() + SLICE_MS;
      const slice = await this.slice(
        root, job.seat, () => job.ended || performance.now() >= sliceEnd, timer, job);
      if (!slice) return null;
      const move = { choice: slice.selectedIndex, report: slice.summary };
      publish(move, slice.completedSimulations);
      if (!job.ended && !slice.finished) {
        await nextTask(); // Also yield after a slice with no pending evaluations.
        if (!job.ended) continue;
      }
      return job.kind === "move" ? move : null;
    }
  }

  // One search of `root` for `seat` that ends once `stop()` holds or `timer`, if any, ends
  // it, and the root can produce a result, or at resource pressure. It
  // keeps its tree for the next slice.
  private async slice(
    root: SearchRoot, seat: number, stop: () => boolean, timer: TurnTimer | null, job: Job,
  ): Promise<Slice | null> {
    if (this.busy) throw new Error("one search runs at a time");
    this.busy = true;
    try {
      const { driver, advance } = this.search ??= this.actor(this.maxGamePlies, this.config);
      driver.beginPlay(root, this.searchBytes, timer);
      let yielded = performance.now();
      while (driver.running()) {
        if (job.expired) {
          this.close(); // Unfinished root: do not request another evaluation to drain it.
          return null;
        }
        if (stop()) driver.stop();
        await advance(YIELD_MS);
        if (driver.running() && performance.now() - yielded >= YIELD_MS) {
          await nextTask();
          yielded = performance.now();
        }
      }
      const end = driver.playEnd();
      const report = JSON.parse(driver.summary(seat));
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
      // Failed evaluations abandon pending leaves. A resume needs a fresh driver, after
      // the outstanding evaluator settled; neither the tree nor memo may be reused.
      this.close();
      throw failure;
    } finally {
      this.busy = false;
    }
  }
}
