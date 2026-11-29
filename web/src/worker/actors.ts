// Browser composition of the two published actor formats. A loaded actor is shared;
// calling it creates a seat's own search and its evaluation step.
import type { Engine, NativeActor, SearchDriver } from "./engine.js";
import { createModel, type Backend } from "./inference.js";
import type { StagedFile, StagedModel } from "./types.js";

export interface ActorSearch {
  driver: SearchDriver;
  advance(milliseconds: number): void | Promise<void>;
}

export type OpenActor = (maxGamePlies: number, search: object) => ActorSearch;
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

// The canonical loaders read files. Lend them the verified buffers in MEMFS for this
// synchronous call only; neither the download nor a second copy of the weights is cached.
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

export async function openActor(engine: Engine, actor: StagedModel, base: string, backend: Backend): Promise<OpenActor> {
  if ("graph" in actor) {
    const model = await createModel(engine, await verifiedFile(actor.graph, base), backend);
    return (plies, search) => {
      const driver = new engine.EatSearchDriver(plies, actor.policy_law, JSON.stringify(search), model.leafBatch);
      return { driver, async advance() {
        const result = await model.run(driver.inputs());
        driver.supply(result.policy, result.wdl);
      } };
    };
  }
  const [value, policy] = await Promise.all([verifiedFile(actor.value, base), verifiedFile(actor.policy, base)]);
  const model = loadWeights(engine, value, policy, actor.actor.payload_sha256);
  return (plies, search) => {
    const driver = new engine.SearchDriver(plies, JSON.stringify(search), NNUE_LEAF_BATCH);
    return { driver, advance: (ms) => model.advance(driver, ms) };
  };
}
