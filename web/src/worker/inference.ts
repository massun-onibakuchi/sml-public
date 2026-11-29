// One ONNX actor on ONNX Runtime Web: the exact staged graph, checked against its digest,
// on the WebAssembly CPU runtime or, when chosen, the WebGPU runtime.

import type * as Ort from "onnxruntime-web/wasm";
import type { Engine, OrtFeed } from "./engine.js";

export type Backend = "wasm" | "webgpu";
export type BackendPreference = Backend | "auto";
type Runtime = typeof Ort;

export interface Evaluation {
  policy: Float32Array;
  wdl: Float32Array;
}

export interface Model {
  backend: Backend;
  /** Leaves the search descends per `run` (`docs/specs/search.md#leaf-batches`). */
  leafBatch: number;
  run(feeds: Record<string, OrtFeed>): Promise<Evaluation>;
}

// Each backend's leaf batch (docs/specs/web.md, "Model and search").
export const LEAF_BATCH: Record<Backend, number> = { wasm: 1, webgpu: 16 };

let runtimeBase: URL | null = null;
let cpu: Promise<Runtime> | null = null;
let gpu: Promise<Runtime> | null = null;

function cpuThreads(): number {
  if (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer === "undefined") return 1;
  // Leave capacity for the board and other applications. Memory is an optional,
  // coarse browser hint, not a requirement for running on Safari/Firefox.
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const cap = memory !== undefined && memory <= 4 ? 2 : 4;
  return Math.max(1, Math.min(cap, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
}

export function configureRuntime(base: string): void {
  runtimeBase = new URL("ort/", base);
}

export function webGpuAvailable(): boolean {
  return "gpu" in navigator && typeof DecompressionStream !== "undefined";
}

async function runtime(backend: Backend): Promise<Runtime> {
  if (!runtimeBase) throw new Error("ONNX Runtime base URL has not been configured");
  const base = runtimeBase;
  if (backend === "wasm") {
    cpu ??= import("onnxruntime-web/wasm").then((loaded) => {
      // Pthreads need the original same-origin module, not the application's chunk.
      loaded.env.wasm.wasmPaths = {
        wasm: new URL("ort-wasm-simd-threaded.wasm", base).href,
        mjs: new URL("ort-wasm-simd-threaded.mjs", base).href,
      };
      loaded.env.wasm.numThreads = cpuThreads();
      return loaded;
    });
    return cpu;
  }
  // Imported on first use: WebGPU is opt-in, and its runtime is several times the CPU one.
  gpu ??= (async () => {
    const [loaded, response] = await Promise.all([
      import("onnxruntime-web/webgpu"),
      fetch(new URL("ort-wasm-simd-threaded.asyncify.wasm.gz", base)),
    ]);
    if (!response.ok || !response.body) throw new Error(`WebGPU runtime fetch failed: HTTP ${response.status}`);
    const decoded = response.body.pipeThrough(new DecompressionStream("gzip"));
    loaded.env.wasm.wasmBinary = await new Response(decoded).arrayBuffer();
    loaded.env.wasm.numThreads = 1;
    return loaded;
  })();
  return gpu;
}

export async function createModel(engine: Engine, bytes: Uint8Array, backend: Backend): Promise<Model> {
  if (backend === "webgpu" && !webGpuAvailable()) throw new Error("WebGPU is unavailable in this browser");
  const ort = await runtime(backend);
  const session = await ort.InferenceSession.create(engine.boundGraph(bytes), {
    executionProviders: [backend],
    graphOptimizationLevel: "all",
  }).finally(() => {
    // ORT only reads these bytes on its first initialization.
    if (backend === "webgpu") delete ort.env.wasm.wasmBinary;
  });
  return {
    backend,
    leafBatch: LEAF_BATCH[backend],
    async run(feeds) {
      const tensors: Record<string, InstanceType<Runtime["Tensor"]>> = {};
      for (const [name, feed] of Object.entries(feeds)) {
        tensors[name] = new ort.Tensor(feed.type, feed.data, feed.dims);
      }
      const outputs = await session.run(tensors);
      return {
        policy: outputs.policy_logits.data as Float32Array,
        wdl: outputs.wdl_logits.data as Float32Array,
      };
    },
  };
}
