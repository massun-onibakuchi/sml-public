// The browser build's `transport.js`: the shared board (ui/static) talks to a Web Worker
// that owns the match, instead of the localhost server. It also adds this browser's own
// setting: the inference backend.

// An answer is a small object or JSON text (states, listings, the config), parsed here.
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

// The server API's paths and JSON shapes; a GET query becomes the request body.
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

interface Preferences {
  backend: string;
  webgpu: boolean;
  active_backend: string | null;
}

const BACKEND_NAMES: Record<string, string> = { wasm: "CPU", webgpu: "GPU" };

// The browser build's addition to the match dialog: the AI's processor, a developer choice,
// inside the dialog's Advanced section.
function installPreferences(): void {
  const advanced = document.getElementById("set-advanced");
  if (!advanced) return;
  const backend = document.createElement("div");
  backend.innerHTML = `
    <label>Processor for compatible AI players
      <select id="web-backend" data-testid="web-backend">
        <option value="auto">Automatic (CPU)</option>
        <option value="wasm">CPU (WebAssembly)</option>
        <option value="webgpu">GPU (WebGPU)</option>
      </select>
    </label>
    <p class="muted" id="web-backend-note"></p>`;
  advanced.append(...backend.children);
  document.getElementById("web-backend")?.addEventListener("change", () => void savePreferences().catch(showError));
  document.getElementById("btn-settings")?.addEventListener("click", () => void refreshPreferences().catch(showError));
  void refreshPreferences().catch(showError);
  // Pondering grows the search tree during a human's turn: opt-in where memory is scarce.
  // The default, which Quick Game also reads, not merely the current state.
  (document.getElementById("set-ponder") as HTMLInputElement).defaultChecked = false;
}

async function refreshPreferences(): Promise<void> {
  const preferences = await call("/api/preferences") as Preferences;
  const backend = document.getElementById("web-backend") as HTMLSelectElement;
  backend.value = preferences.backend;
  (backend.querySelector("option[value=webgpu]") as HTMLOptionElement).disabled = !preferences.webgpu;
  const current = preferences.active_backend ? BACKEND_NAMES[preferences.active_backend] ?? preferences.active_backend : null;
  (document.getElementById("web-backend-note") as HTMLElement).textContent =
    (current ? `Processor selected for this match: ${current}. ` : "") + "Changes apply to the next match. CPU-only players are unaffected.";
}

async function savePreferences(): Promise<void> {
  const backend = (document.getElementById("web-backend") as HTMLSelectElement).value;
  await call("/api/preferences", { backend });
  await refreshPreferences();
}

installPreferences();
Object.assign(globalThis, { api, exportLog });
