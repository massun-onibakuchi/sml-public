// Serve web/dist locally: `npm run serve [-- PORT]`. Applies the site's `_headers` as
// Cloudflare static assets do (prefix `*` rules), without caching, so local runs see the
// production CSP and rebuilds show at once.

import { createReadStream, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const web = fileURLToPath(new URL("..", import.meta.url));
const root = join(web, "dist/");
const port = Number(process.argv[2] ?? process.env.PORT ?? 8780);
const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".glb": "model/gltf-binary",
  ".map": "application/json",
};

// [[path pattern, [[name, value], ...]], ...] from `_headers`.
const rules = [];
for (const line of readFileSync(join(root, "_headers"), "utf8").split("\n")) {
  if (!line.trim() || line.trimStart().startsWith("#")) continue;
  if (!/^\s/.test(line)) rules.push([line.trim(), []]);
  else rules.at(-1)[1].push(line.trim().split(/:\s*(.*)/s).slice(0, 2));
}
const matches = (pattern, path) => (pattern.endsWith("*") ? path.startsWith(pattern.slice(0, -1)) : path === pattern);

createServer((request, response) => {
  // URL paths always use '/', including on Windows. Keep them separate from disk paths.
  let path;
  try {
    path = decodeURIComponent(new URL(request.url, "http://local").pathname);
    if (path.includes("\\") || path.includes("\0")) throw new Error("invalid URL path");
  } catch {
    response.writeHead(400).end("invalid URL path");
    return;
  }
  const file = resolve(root, `.${path.endsWith("/") ? `${path}index.html` : path}`);
  const within = relative(root, file);
  if (within === ".." || within.startsWith(`..${sep}`) || isAbsolute(within)) {
    response.writeHead(403).end();
    return;
  }
  try {
    if (!statSync(file).isFile()) throw new Error("not a file");
  } catch {
    response.writeHead(404).end("not found");
    return;
  }
  const headers = { "Content-Type": types[extname(file)] ?? "application/octet-stream" };
  for (const [pattern, entries] of rules) {
    if (matches(pattern, path)) for (const [name, value] of entries) headers[name] = value;
  }
  headers["Cache-Control"] = "no-store";
  response.writeHead(200, headers);
  createReadStream(file).pipe(response);
}).listen(port, "127.0.0.1", () => console.log(`serving ${root} at http://127.0.0.1:${port}/`));
