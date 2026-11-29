// The browser board's match owner: the localhost server's JSON API (`splendor_play/server.py`),
// answered inside a Web Worker by the same native match host. One live match; a new or
// restored match replaces it.

import { engineError, loadEngine } from "./engine.js";
import type { Engine, HostMatch } from "./engine.js";
import { configureRuntime, LEAF_BATCH, webGpuAvailable, type Backend } from "./inference.js";
import { openActor, NNUE_LEAF_BATCH, type OpenActor } from "./actors.js";
import { LOG_CONTRACT, Match } from "./match.js";
import { Searcher } from "./search.js";
import { listing, Store, type Preferences } from "./store.js";
import type { Json, Setup } from "./types.js";

interface Request {
  id: number;
  path: string;
  body?: unknown;
}

type Answer = string | object;

const base = self.location.href;
const SETUP_CONTRACT = "sml-web-setup-v4";
// deviceMemory is a coarse, optional GiB hint, not free RAM. Leave room for
// the board, weights, ORT and allocator growth. Use a modest unknown tier.
const memoryGiB = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 3;
const MATCH_SEARCH_BYTES = Math.min(256, Math.max(16, memoryGiB * 32)) * 2 ** 20;

function field(body: unknown, name: string): unknown {
  if (typeof body !== "object" || body === null) return undefined;
  const record: Record<string, unknown> = { ...body };
  return record[name];
}

// A seat a request names, or null for the match's default.
function seatField(body: unknown): number | null {
  const seat = field(body, "seat");
  return typeof seat === "number" ? seat : null;
}

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(new URL(path, base));
  if (!response.ok) throw new Error(`cannot load ${path}: HTTP ${response.status}`);
  return await response.json() as T;
}

class Host {
  private match: Match | null = null;
  private matchId = 0;
  private backend: Backend = "wasm";
  private readonly models = new Map<string, OpenActor>();
  // Archive writes land in order; a game's latest log replaces its earlier ones.
  private saving: Promise<void> = Promise.resolve();

  constructor(
    private readonly engine: Engine,
    private readonly setup: Setup,
    private readonly store: Store,
  ) {}

  config(): string {
    const actors = this.setup.models.map(({ label, actor }) => ({ label, actor }));
    return `{"actors":${JSON.stringify(actors)},"conditions":${JSON.stringify(this.conditions())}`
      + `,"max_game_plies":${this.setup.max_game_plies},"catalog":${this.engine.catalogView()}}`;
  }

  state(query: unknown): string {
    if (this.match === null) return '{"match_id":null}';
    const since = field(query, "match") === this.matchId ? field(query, "since") : null;
    const state = this.match.state(seatField(query), typeof since === "number" ? since : null);
    // The native state is a JSON object; the worker names which match it belongs to.
    return `{"match_id":${this.matchId},${state.slice(1)}`;
  }

  current(body: unknown): Match {
    if (this.match === null) throw new Error("no match has been set up");
    if (field(body, "match_id") !== this.matchId) throw new Error("this match has been replaced");
    return this.match;
  }

  async newMatch(raw: unknown): Promise<void> {
    await this.install("new", async () => {
      const backend = await this.preferredBackend();
      return [this.engine.HostMatch.create(this.host(backend), JSON.stringify(raw), Date.now()), backend];
    });
  }

  // Restart a logged match, from an uploaded log or an archived game.
  async restore(raw: unknown): Promise<void> {
    if ((field(raw, "log") === undefined) === (field(raw, "game_id") === undefined)) {
      throw new Error("restore needs exactly one of log or game_id");
    }
    await this.install("restored", async () => {
      // Read an archived log only once the live match is closed and its last write landed.
      const log = field(raw, "log") === undefined
        ? await this.store.loadGame(String(field(raw, "game_id")))
        : JSON.stringify(field(raw, "log"));
      const backend = await this.preferredBackend();
      return [this.engine.HostMatch.restore(this.host(backend), log, performance.now()), backend];
    });
  }

  async preferencesView(): Promise<{ [key: string]: Json }> {
    const { backend, table, effects } = await this.preferences();
    return {
      backend,
      table,
      effects,
      webgpu: webGpuAvailable(),
      active_backend: this.match === null ? null : this.backend,
    };
  }

  // Saves the preferences a request names; each is optional.
  async setPreferences(raw: unknown): Promise<void> {
    const update: Partial<Preferences> = {};
    const backend = field(raw, "backend");
    if (backend !== undefined) {
      if (backend !== "auto" && backend !== "wasm" && backend !== "webgpu") {
        throw new Error("backend must be auto, wasm or webgpu");
      }
      if (backend === "webgpu" && !webGpuAvailable()) throw new Error("WebGPU is unavailable in this browser or deployment");
      update.backend = backend;
    }
    const table = field(raw, "table");
    if (table !== undefined) {
      if (table !== "3d" && table !== "2d") throw new Error("table must be 3d or 2d");
      update.table = table;
    }
    const effects = field(raw, "effects");
    if (effects !== undefined) {
      if (typeof effects !== "boolean") throw new Error("effects must be true or false");
      update.effects = effects;
    }
    await this.store.savePreferences(update);
  }

  async archive(): Promise<string> {
    return listing(this.engine, await this.store.games());
  }

  exportLog(body: unknown): { name: string; text: string } {
    if (this.match === null) throw new Error("no match has been set up");
    const name = `splendor-${this.match.gameId}`;
    return field(body, "format") === "json"
      ? { name: `${name}.json`, text: this.match.exportLog(seatField(body)) }
      : { name: `${name}.txt`, text: this.match.exportText(seatField(body)) };
  }

  // The stored preferences; a WebGPU choice this browser can no longer honour reverts to automatic.
  private async preferences(): Promise<Preferences> {
    const preferences = await this.store.preferences();
    if (preferences.backend === "webgpu" && !webGpuAvailable()) return this.store.savePreferences({ backend: "auto" });
    return preferences;
  }

  private async preferredBackend(): Promise<Backend> {
    return (await this.preferences()).backend === "webgpu" ? "webgpu" : "wasm";
  }

  // The execution settings that produced the moves. NNUE does not run on WebGPU.
  private conditions(backend: Backend = this.backend): { [key: string]: Json } {
    return {
      search: this.setup.search, leaf_batches: { eat: LEAF_BATCH[backend], nnue: NNUE_LEAF_BATCH },
      match_search_bytes: MATCH_SEARCH_BYTES,
    };
  }

  // The native host description: the log contract, rules and the offered actors.
  private host(backend: Backend): string {
    return JSON.stringify({
      log_contract: LOG_CONTRACT,
      max_game_plies: this.setup.max_game_plies,
      conditions: this.conditions(backend),
      actors: this.setup.models.map(({ label, actor }) => ({
        name: label, identity: actor.payload_sha256, summary: { label, actor },
      })),
    });
  }

  // Each agent seat's searcher, with its own tree; seats of one actor share its model.
  private async prepare(native: HostMatch, backend: Backend, searchers: Map<number, Searcher>): Promise<void> {
    const agents = [...native.seats().entries()].filter(([, seat]) => seat.kind === "agent");
    for (const [seat, { identity }] of agents) {
      const staged = this.setup.models.find((model) => model.actor.payload_sha256 === identity);
      if (!staged) throw new Error(`no staged actor ${identity}`);
      const key = "graph" in staged ? `${identity}:${backend}` : identity;
      let model = this.models.get(key);
      if (!model) {
        model = await openActor(this.engine, staged, base, backend);
        this.models.set(key, model);
      }
      searchers.set(seat, new Searcher(this.engine, model, this.setup.max_game_plies, this.setup.search,
        Math.floor(MATCH_SEARCH_BYTES / agents.length)));
    }
  }

  private persist(gameId: string, log: string): void {
    this.saving = this.saving.then(() => this.store.saveGame(gameId, log)).catch((error) => {
      console.error("archive write failed", error);
    });
  }

  private async close(): Promise<void> {
    const previous = this.match;
    this.match = null;
    if (previous !== null) await previous.close();
    await this.saving;
  }

  private async install(kind: "new" | "restored", create: () => Promise<[HostMatch, Backend]>): Promise<void> {
    await this.close();
    const [native, backend] = await create();
    this.backend = backend;
    const searchers = new Map<number, Searcher>();
    try {
      // A newly dealt match has no jobs until Start. Publish it to state polls
      // while the serialized creation command is still preparing its players.
      if (kind === "restored") await this.prepare(native, backend, searchers);
      this.match = new Match(this.engine, native, searchers, (gameId, log) => this.persist(gameId, log));
      this.matchId += 1;
      if (kind === "new") await this.prepare(native, backend, searchers);
    } catch (error) {
      if (this.match) await this.close();
      else {
        for (const searcher of searchers.values()) searcher.close();
        native.delete();
      }
      throw error;
    }
  }
}

let activeEngine: Engine | null = null;

// A native exception's message once the engine is loaded; any other error's message.
function errorMessage(error: unknown): string {
  if (activeEngine) return engineError(activeEngine, error).message;
  return error instanceof Error ? error.message : String(error);
}

async function start(): Promise<Host> {
  const [engine, setup, store] = await Promise.all([
    loadEngine(new URL("engine/", base).href),
    fetchJson<Setup>("setup.json"),
    Store.open(),
  ]);
  activeEngine = engine;
  if (setup.setup_contract !== SETUP_CONTRACT) throw new Error(`setup.json is not ${SETUP_CONTRACT}`);
  configureRuntime({
    wasm: new URL("ort/ort-wasm-simd-threaded.wasm", base).href,
    webgpu: setup.webgpu_runtime_url === null ? null : new URL(setup.webgpu_runtime_url, base).href,
  });
  return new Host(engine, setup, store);
}

const ready = start();
void ready.catch((error: unknown) => self.postMessage({ fatal: errorMessage(error) }));
// Mutations run one at a time, as the server serializes them: no command reaches a match
// while it is being replaced.
let commands: Promise<unknown> = Promise.resolve();

async function handle({ path, body }: Request): Promise<Answer> {
  const host = await ready;
  switch (path) {
    case "/api/config": return host.config();
    case "/api/state": return host.state(body);
    case "/api/archive": return host.archive();
    case "/api/preferences":
      if (body !== undefined) await host.setPreferences(body);
      return host.preferencesView();
    case "/api/export": return host.exportLog(body);
    default: break;
  }
  const command = commands.then(async () => {
    if (path === "/api/match") return host.newMatch(body);
    if (path === "/api/restore") return host.restore(body);
    const match = host.current(body);
    if (path === "/api/start") return match.start();
    if (path === "/api/pause") return match.pause();
    if (path === "/api/resume") return match.resume();
    if (path === "/api/play") return match.play(field(body, "key"), field(body, "revision"));
    if (path === "/api/analyze") return match.analyze(field(body, "history_index") ?? null);
    throw new Error("not found");
  });
  commands = command.catch(() => undefined);
  await command;
  return { ok: true };
}

self.addEventListener("message", (event: MessageEvent<Request>) => {
  const request = event.data;
  handle(request).then(
    (answer) => self.postMessage(typeof answer === "string"
      ? { id: request.id, ok: true, json: answer }
      : { id: request.id, ok: true, value: answer }),
    (error: unknown) => self.postMessage({ id: request.id, ok: false, error: errorMessage(error) }),
  );
});
