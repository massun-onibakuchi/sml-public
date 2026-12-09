// A loaded actor is shared; opening it creates a seat's own search under the actor's operator.
import type { Engine, NativeActor, SearchDriver, SearchRoot } from "./engine.js";
import { createModel, type Backend } from "./inference.js";
import type { Operator, StagedFile, StagedModel } from "./types.js";

export interface ActorSearch {
  driver: SearchDriver;
  /**
   * Async models await `settle` between evaluation and supply; a stop requested there ends the
   * search on that evaluation if the root is ready.
   */
  advance(milliseconds: number, settle: () => Promise<void>): void | Promise<void>;
  /** Native rounds service the queue after advance; ORT in settle. */
  synchronous: boolean;
}

export interface OpenActor {
  /** The searching agent's `seat` folds the other seats' choices into its belief. */
  open(maxGamePlies: number, seat: number): ActorSearch;
  /**
   * Pays ONNX first-call cost (WebGPU shader compilation) before clocks run. `root` is
   * borrowed.
   */
  warm?(root: SearchRoot, maxGamePlies: number): Promise<void>;
}

export const NNUE_LEAF_BATCH = 1;

export async function verifiedFile(file: StagedFile, base: string): Promise<Uint8Array> {
  const response = await fetch(new URL(file.path, base));
  if (!response.ok) throw new Error(`cannot download ${file.path}: HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (bytes.byteLength !== file.byte_count || digest !== file.sha256) {
    throw new Error(`${file.path} does not match its staged digest`);
  }
  return bytes;
}

// The loaders read files: lend the verified buffers via MEMFS for this call only.
function loadWeights(engine: Engine, value: Uint8Array, policy: Uint8Array, identity: string): NativeActor {
  const files = [["/value.nnue", value], ["/policy.nnue", policy]] as const;
  let written = 0;
  try {
    for (const [path, bytes] of files) {
      engine.FS.writeFile(path, bytes, { canOwn: true });
      written++;
    }
    return new engine.NnueActor(files[0][0], files[1][0], identity);
  } finally {
    while (written > 0) engine.FS.unlink(files[--written][0]);
  }
}

export async function openActor(
  engine: Engine, actor: StagedModel, operator: Operator, base: string, backend: Backend,
): Promise<OpenActor> {
  const search = JSON.stringify(operator.search);
  const belief = JSON.stringify(operator.belief);
  if ("graph" in actor) {
    const model = await createModel(engine, await verifiedFile(actor.graph, base), backend);
    const driver = (plies: number, seat: number, seatBelief: string) =>
      new engine.EatSearchDriver(plies, actor.policy_law, search, seatBelief, seat, model.leafBatch);
    return {
      open(plies, seat) {
        const eat = driver(plies, seat, belief);
        return {
          driver: eat,
          synchronous: false,
          async advance(_milliseconds, settle) {
            const result = await model.run(eat.inputs());
            await settle();
            eat.supply(result.policy, result.wdl);
          },
        };
      },
      async warm(root, plies) {
        // The root's pending expansion is the one evaluation; never supplied.
        const eat = driver(plies, 0, "null");
        try {
          eat.begin(root, 1);
          if (eat.running()) await model.run(eat.inputs());
        } finally {
          eat.delete();
        }
      },
    };
  }
  const [value, policy] = await Promise.all([verifiedFile(actor.value, base), verifiedFile(actor.policy, base)]);
  const model = loadWeights(engine, value, policy, actor.actor.payload_sha256);
  return {
    open(plies, seat) {
      const driver = new engine.SearchDriver(plies, search, belief, seat, NNUE_LEAF_BATCH);
      return { driver, synchronous: true, advance: (ms) => model.advance(driver, ms) };
    },
  };
}
