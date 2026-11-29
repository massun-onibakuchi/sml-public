// Browser feasibility benchmark (`bench.html`): per-backend single-leaf inference latency
// and agreement, then open-ended search throughput, evaluator calls and engine heap growth
// with retained root visits at each leaf batch, through the same runtimes the board uses.
// Results land in `globalThis.benchResult` for scripts/bench-browser.mjs.
//   ?evaluations=200&visits=2000,20000&leaf_batches=1,8,16&backends=wasm,webgpu

import { env as ortEnv } from "onnxruntime-web/wasm";
import createEngine from "sml-engine";
import type { Engine, EatSearchDriver } from "./worker/engine.js";
import { verifiedFile } from "./worker/actors.js";
import { configureRuntime, createModel, LEAF_BATCH, webGpuAvailable, type Backend, type Model } from "./worker/inference.js";
import type { Setup } from "./worker/types.js";

const base = document.baseURI;
const params = new URL(location.href).searchParams;
const evaluations = Number(params.get("evaluations") ?? 200);
const visits = (params.get("visits") ?? "2000,20000").split(",").map(Number);
const leafBatches = params.get("leaf_batches")?.split(",").map(Number) ?? null;
const requested = (params.get("backends") ?? "wasm,webgpu").split(",") as Backend[];

// Drives the running search to completion; returns its evaluator calls, leaves, the
// seconds spent awaiting inference and the longest call in milliseconds.
async function drive(driver: EatSearchDriver, model: Model): Promise<{ calls: number; leaves: number; inference: number; longest: number }> {
  let calls = 0;
  let leaves = 0;
  let inference = 0;
  let longest = 0;
  while (driver.running()) {
    const feeds = driver.inputs();
    leaves += feeds.action_masks.dims[0];
    const started = performance.now();
    const output = await model.run(feeds);
    const elapsed = performance.now() - started;
    inference += elapsed;
    longest = Math.max(longest, elapsed);
    driver.supply(output.policy, output.wdl);
    calls += 1;
  }
  return { calls, leaves, inference: inference / 1000, longest };
}

async function main(): Promise<object> {
  const engine = await createEngine({ locateFile: (file: string) => new URL(`engine/${file}`, base).href }) as Engine;
  const setup = await (await fetch(new URL("setup.json", base))).json() as Setup;
  configureRuntime({
    wasm: new URL("ort/ort-wasm-simd-threaded.wasm", base).href,
    webgpu: setup.webgpu_runtime_url === null ? null : new URL(setup.webgpu_runtime_url, base).href,
  });
  const staged = setup.models.findLast((actor) => "graph" in actor);
  if (!staged) throw new Error("The ONNX backend benchmark needs a staged EAT actor");
  const bytes = await verifiedFile(staged.graph, base);
  // The setup position of a two-human match: no agent schedule runs, the root is the
  // benchmark's own.
  const match = engine.HostMatch.create(JSON.stringify({
    log_contract: "sml-match-log-v1", max_game_plies: setup.max_game_plies, conditions: {}, actors: [],
  }), JSON.stringify({
    seats: [{ kind: "human" }, { kind: "human" }],
    time_control: { kind: "bank", seconds: 3600 }, show_analysis: false, seed: "42",
  }), Date.now());
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  const backends: Backend[] = [];
  for (const backend of requested) {
    if (backend === "wasm" || (webGpuAvailable() && gpu && await gpu.requestAdapter())) backends.push(backend);
  }
  const results: Record<string, object> = {};
  const opening = new Map<Backend, Awaited<ReturnType<Model["run"]>>>();
  for (const backend of backends) {
    const model = await createModel(engine, bytes, backend);
    const root = match.root();
    const probe = new engine.EatSearchDriver(setup.max_game_plies, staged.policy_law, setup.search, 1);
    probe.begin(root, 1);
    const feeds = probe.inputs();
    opening.set(backend, await model.run(feeds));
    const latencies: number[] = [];
    for (let index = 0; index < evaluations; index += 1) {
      const started = performance.now();
      await model.run(feeds);
      latencies.push(performance.now() - started);
    }
    latencies.sort((a, b) => a - b);
    probe.delete();
    const searches = [];
    for (const leafBatch of leafBatches ?? [LEAF_BATCH[backend]]) {
      // A fresh tree per leaf batch; its root evaluation stays outside the timings.
      const driver = new engine.EatSearchDriver(setup.max_game_plies, staged.policy_law, setup.search, leafBatch);
      driver.begin(root, 1);
      await drive(driver, model);
      for (const limit of visits) {
        const before = engine.HEAP8.byteLength;
        const started = performance.now();
        driver.begin(root, limit);
        const work = await drive(driver, model);
        const elapsed = (performance.now() - started) / 1000;
        const simulations = driver.completedSimulations();
        searches.push({
          leaf_batch: leafBatch,
          root_visit_limit: limit,
          simulations,
          evaluator_calls: work.calls,
          evaluated_leaves: work.leaves,
          leaves_per_call: work.leaves / work.calls,
          seconds: elapsed,
          inference_seconds: work.inference,
          longest_call_ms: work.longest,
          simulations_per_second: simulations / elapsed,
          heap_mib_before: before / 2 ** 20,
          heap_mib_after: engine.HEAP8.byteLength / 2 ** 20,
        });
      }
      driver.delete();
    }
    root.delete();
    results[backend] = {
      latency_ms: { min: latencies[0], p50: latencies[Math.floor(latencies.length / 2)], p90: latencies[Math.floor(latencies.length * 0.9)] },
      searches,
    };
  }
  match.delete();
  // Compare both network heads, regardless of execution order. A GPU-only run has no WASM reference.
  const wasm = opening.get("wasm");
  for (const [backend, outputs] of opening) {
    const deviation = (head: keyof typeof outputs) => wasm
      ? outputs[head].reduce((max, value, i) => Math.max(max, Math.abs(value - wasm[head][i])), 0) : null;
    Object.assign(results[backend], {
      max_policy_deviation_from_wasm: deviation("policy"), max_wdl_deviation_from_wasm: deviation("wdl"),
    });
  }
  return { user_agent: navigator.userAgent, ort: ortEnv.versions.web ?? "unknown", model: staged.actor.payload_sha256, results };
}

main().then(
  (result) => { Object.assign(globalThis, { benchResult: result }); document.body.textContent = JSON.stringify(result, null, 1); },
  (error: unknown) => { Object.assign(globalThis, { benchResult: { error: String(error) } }); document.body.textContent = String(error); },
);
