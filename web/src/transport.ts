// The browser build's `transport.js`: the board talks to a Web Worker instead of the localhost
// server.

import type { Backend } from "./worker/inference.js";
import type { PreferencesView } from "./worker/store.js";

interface Reply {
  id: number;
  ok: boolean;
  value?: unknown;
  json?: string;
  error?: string;
}

const worker = new Worker(new URL("worker.js", document.baseURI), { type: "module" });
const pending = new Map<number, PromiseWithResolvers<unknown>>();
let nextId = 0;
let workerFailure: Error | null = null;

function showError(error: unknown): void {
  const node = document.getElementById("toast");
  if (node) {
    node.textContent = error instanceof Error ? error.message : String(error);
    node.hidden = false;
  }
}

function failWorker(message: string): void {
  workerFailure ??= new Error(`The game engine failed to start: ${message}`);
  for (const waiter of pending.values()) waiter.reject(workerFailure);
  pending.clear();
  worker.terminate();
  showError(workerFailure);
}

worker.addEventListener("message", (event: MessageEvent<Reply | { fatal: string }>) => {
  if ("fatal" in event.data) {
    failWorker(event.data.fatal);
    return;
  }
  const { id, ok, value, json, error } = event.data;
  const waiter = pending.get(id);
  pending.delete(id);
  if (ok) waiter?.resolve(json === undefined ? value : JSON.parse(json));
  else waiter?.reject(new Error(error));
});

worker.addEventListener("error", (event) => failWorker(event.message || "worker startup failed"));

function call(path: string, body?: unknown): Promise<unknown> {
  if (workerFailure) return Promise.reject(workerFailure);
  const id = nextId;
  nextId += 1;
  const waiter = Promise.withResolvers<unknown>();
  pending.set(id, waiter);
  worker.postMessage({ id, path, body });
  return waiter.promise;
}

// A GET query becomes the request body.
function api(path: string, body?: unknown): Promise<unknown> {
  const url = new URL(path, "http://board");
  if (body === undefined && url.search) {
    const query: Record<string, number | null> = {};
    url.searchParams.forEach((value, name) => { query[name] = value === "" ? null : Number(value); });
    return call(url.pathname, query);
  }
  return call(url.pathname, body);
}

function exportLog(kind: "json" | "text", seat: number): Promise<unknown> {
  return call("/api/export", { format: kind, seat });
}

const BACKEND_NAMES: Record<Backend, string> = { wasm: "CPU", webgpu: "GPU" };

// Adds the AI processor choice to the dialog's Advanced section.
function installPreferences(): void {
  const advanced = document.getElementById("set-advanced");
  if (!advanced) return;
  const backend = document.createElement("div");
  backend.innerHTML = `
    <label>Processor for compatible AI players
      <select id="web-backend" data-testid="web-backend" disabled>
        <option value="auto">Automatic (CPU)</option>
        <option value="wasm">CPU (WebAssembly)</option>
        <option value="webgpu" disabled>GPU (WebGPU)</option>
      </select>
    </label>
    <p class="muted" id="web-backend-note"></p>`;
  advanced.append(...backend.children);
  document.getElementById("web-backend")?.addEventListener("change", () => void savePreferences().catch(showError));
  document.getElementById("btn-settings")?.addEventListener("click", () => void refreshPreferences().catch(showError));
  void refreshPreferences().catch(showError);
  // Pondering grows the tree during a human's turn: opt-in where memory is scarce. Quick Game
  // reads the default.
  (document.getElementById("set-ponder") as HTMLInputElement).defaultChecked = false;
}

async function refreshPreferences(): Promise<void> {
  const preferences = await call("/api/preferences") as PreferencesView;
  const backend = document.getElementById("web-backend") as HTMLSelectElement;
  backend.value = preferences.backend;
  (backend.querySelector("option[value=webgpu]") as HTMLOptionElement).disabled = !preferences.webgpu;
  backend.disabled = false;
  const current = preferences.active_backend ? BACKEND_NAMES[preferences.active_backend] : null;
  (document.getElementById("web-backend-note") as HTMLElement).textContent =
    (current ? `Processor selected for this match: ${current}. ` : "") + "Changes apply to the next match. CPU-only players are unaffected.";
}

// The backend also chooses the default AI seat.
async function savePreferences(): Promise<void> {
  const backend = (document.getElementById("web-backend") as HTMLSelectElement).value;
  await call("/api/preferences", { backend });
  await refreshPreferences();
  window.dispatchEvent(new Event("board-config"));
}

installPreferences();
Object.assign(globalThis, { api, exportLog });
