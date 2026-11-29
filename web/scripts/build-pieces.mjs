// Compile the 3D table's pieces (pieces/pieces.mjs) with three-live's authoring runtime and
// CAD plugin into one GLB of named meshes; three-live validates the scene's quotas on export.
// `node scripts/build-pieces.mjs [OUT]` writes build/pieces/pieces.glb by default; build.mjs
// calls `compilePieces` itself.

import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { buildPieces, PIECE_NAMES } from "../pieces/pieces.mjs";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
// The CommonJS builds: the package's ES builds lack a module type, which Node warns about.
const require = createRequire(import.meta.url);
const { THREE } = require("three-live/author");
const { installCadExtension } = require("three-live/cad");
installCadExtension(THREE);

export async function compilePieces(out = join(web, "build/pieces/pieces.glb")) {
  const scene = buildPieces(THREE);
  const names = [];
  scene.traverse((node) => { if (node.isMesh) names.push(node.name); });
  const missing = PIECE_NAMES.filter((name) => !names.includes(name));
  if (missing.length) throw new Error(`pieces scene lacks ${missing.join(", ")}`);
  const glb = await scene.toGLB();
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, glb);
  return { out, bytes: glb.byteLength, meshes: names.length };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { out, bytes, meshes } = await compilePieces(process.argv[2]);
  console.log(`compiled ${meshes} pieces (${bytes} bytes) into ${out}`);
}
