// Assemble the static site in web/dist: the shared board (ui/static) with the browser
// transport and 3D table, the worker bundle, the engine (its catalog embedded), ONNX Runtime
// Web's wasm, the three-live compiled pieces and the staged models. This is the assembly
// step of `npm run build`, which builds the engine before bundling it.

import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { compilePieces } from "./build-pieces.mjs";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(web, "..");
const dist = join(web, "dist");
const engine = join(web, "build", "engine");
const staged = join(web, "staged");

for (const [path, hint] of [
  [join(engine, "sml-engine.mjs"), "npm run build"],
  [join(staged, "setup.json"), "uv run python web/scripts/stage_models.py …"],
]) {
  if (!existsSync(path)) throw new Error(`missing ${path}: run ${hint}`);
}

const setup = JSON.parse(readFileSync(join(staged, "setup.json"), "utf8"));
if (setup.setup_contract !== "sml-web-setup-v4") {
  throw new Error(`staged ${setup.setup_contract} setup is stale: rerun uv run python web/scripts/stage_models.py …`);
}
const gpuBinary = "ort-wasm-simd-threaded.asyncify.wasm";
const bundledGpu = setup.webgpu_runtime_url === `ort/${gpuBinary}`;
const connectSources = new Set(["'self'"]);
if (setup.webgpu_runtime_url !== null && !bundledGpu) {
  const url = new URL(setup.webgpu_runtime_url);
  if (url.protocol !== "https:" || url.username || url.password || url.hash) {
    throw new Error("external WebGPU runtime must be an absolute HTTPS URL without credentials or a fragment");
  }
  connectSources.add(url.origin);
}

rmSync(dist, { recursive: true, force: true });
mkdirSync(join(dist, "engine"), { recursive: true });
mkdirSync(join(dist, "ort"), { recursive: true });

const common = { bundle: true, minify: true, sourcemap: true, target: "es2022", logLevel: "warning" };
await build({ ...common, entryPoints: [join(web, "src/transport.ts")], outfile: join(dist, "transport.js"), format: "iife" });
// One ES build for worker and benchmark. Split ONNX Runtime from the worker: a
// Tonkotsu or human seat needs neither the CPU runtime nor the WebGPU runtime.
await build({
  ...common,
  entryPoints: { worker: join(web, "src/worker/worker.ts"), bench: join(web, "src/bench.ts") },
  outdir: dist,
  format: "esm",
  splitting: true,
  chunkNames: "chunks/[name]-[hash]",
  alias: { "sml-engine": join(engine, "sml-engine.mjs") },
  // The engine's Node branch never runs in a browser.
  external: ["node:*", "module", "fs", "path", "url", "worker_threads"],
});
// The 3D table replaces the board's table3d.js; three.js sits in a chunk it loads on first use.
// The color catalog page (site/colors.html) draws the same pieces from the same palette.
await build({
  ...common,
  entryPoints: { table3d: join(web, "src/table/entry.ts"), colors: join(web, "src/catalog/colors.ts") },
  outdir: dist,
  format: "esm",
  splitting: true,
  chunkNames: "chunks/[name]-[hash]",
});
await compilePieces(join(dist, "pieces.glb"));

for (const name of ["index.html", "app.js", "analysis.js", "archive.js", "table.js", "palette.css", "style.css"]) {
  cpSync(join(repo, "ui/static", name), join(dist, name));
}
cpSync(join(engine, "sml-engine.wasm"), join(dist, "engine/sml-engine.wasm"));
// CPU-only unless staging explicitly selected an external or bundled WebGPU runtime.
// Bundled WebGPU is for non-Cloudflare hosting: the binary exceeds its 25 MiB asset cap.
const ort = join(web, "node_modules/onnxruntime-web/dist");
const runtimes = ["ort-wasm-simd-threaded.wasm"];
if (bundledGpu) {
  runtimes.push(gpuBinary);
  console.warn("Bundled WebGPU exceeds Cloudflare's 25 MiB asset limit; use an external runtime URL for Cloudflare.");
}
for (const name of runtimes) cpSync(join(ort, name), join(dist, "ort", name));
// Keep the CPU pthread entry point intact: import.meta.url must name this module.
cpSync(join(ort, "ort-wasm-simd-threaded.mjs"), join(dist, "ort", "ort-wasm-simd-threaded.mjs"));
cpSync(staged, dist, { recursive: true });
cpSync(join(web, "site"), dist, { recursive: true });
// The external runtime host must also return CORS allowing the deployed site's origin.
const headersPath = join(dist, "_headers");
const headers = readFileSync(headersPath, "utf8");
if (!headers.includes("connect-src 'self';")) throw new Error("header template is missing connect-src");
writeFileSync(headersPath, headers.replace("connect-src 'self';", `connect-src ${[...connectSources].join(" ")};`));
if (!bundledGpu) {
  for (const path of readdirSync(dist, { recursive: true })) {
    const stat = statSync(join(dist, path));
    if (stat.isFile() && stat.size > 25 * 1024 * 1024) {
      throw new Error(`Cloudflare asset exceeds 25 MiB: ${path}; host it externally`);
    }
  }
}
console.log(`built ${dist}`);
