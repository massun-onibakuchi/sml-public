// The localhost board's JSON API, answered in a Web Worker.

import { engineError, loadEngine } from "./engine.js";
import type { Engine, HostMatch } from "./engine.js";
import { configureRuntime, LEAF_BATCH, webGpuAvailable, type Backend } from "./inference.js";
import { openActor, NNUE_LEAF_BATCH, type OpenActor } from "./actors.js";
import { LOG_CONTRACT, Match } from "./match.js";
import { Searcher } from "./search.js";
import { listing, Store, type Preferences, type PreferencesView } from "./store.js";
import { loadSetup, type Json, type Setup } from "./types.js";

interface Request {
  id: number;
  path: string;
  body?: unknown;
}

type Answer = string | object;

const base = self.location.href;
// deviceMemory is a coarse optional GiB hint, not free RAM.
const memoryGiB = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 3;
const MATCH_SEARCH_BYTES = Math.min(256, Math.max(16, memoryGiB * 32)) * 2 ** 20;

function field(body: unknown, name: string): unknown {
  if (typeof body !== "object" || body === null) return undefined;
  const record: Record<string, unknown> = { ...body };
  return record[name];
}

function requestedSeat(body: unknown): number | null {
  const seat = field(body, "seat");
  return typeof seat === "number" ? seat : null;
}

class Host {
  private match: Match | null = null;
  private matchId = 0;
  private backend: Backend = "wasm";
  private readonly models = new Map<string, OpenActor>();
  private saving: Promise<void> = Promise.resolve();

  constructor(
    private readonly engine: Engine,
    private readonly setup: Setup,
    private readonly store: Store,
  ) {}

  // The preferred backend's default AI seat is last (`docs/specs/versus.md#actors`).
  async config(): Promise<string> {
    const preferred = this.setup.defaults[await this.preferredBackend()];
    const actors = this.setup.models.map(({ label, actor }) => ({ label, actor }))
      .sort((a, b) => Number(a.label === preferred) - Number(b.label === preferred));
    return `{"actors":${JSON.stringify(actors)},"conditions":${JSON.stringify(this.conditions())}`
      + `,"max_game_plies":${this.setup.max_game_plies},"catalog":${this.engine.catalogView()}}`;
  }

  state(query: unknown): string {
    if (this.match === null) return '{"match_id":null}';
    const since = field(query, "match") === this.matchId ? field(query, "since") : null;
    const state = this.match.state(requestedSeat(query), typeof since === "number" ? since : null);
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

  async restore(raw: unknown): Promise<void> {
    if ((field(raw, "log") === undefined) === (field(raw, "game_id") === undefined)) {
      throw new Error("restore needs exactly one of log or game_id");
    }
    await this.install("restored", async () => {
      // Only after the live match is closed and its last write landed.
      const log = field(raw, "log") === undefined
        ? await this.store.loadGame(String(field(raw, "game_id")))
        : JSON.stringify(field(raw, "log"));
      const backend = await this.preferredBackend();
      return [this.engine.HostMatch.restore(this.host(backend), log, performance.now()), backend];
    });
  }

  async preferencesView(): Promise<PreferencesView> {
    const { backend, table, effects } = await this.preferences();
    return {
      backend,
      table,
      effects,
      webgpu: await webGpuAvailable(),
      active_backend: this.match === null ? null : this.backend,
    };
  }

  async setPreferences(raw: unknown): Promise<void> {
    const update: Partial<Preferences> = {};
    const backend = field(raw, "backend");
    if (backend !== undefined) {
      if (backend !== "auto" && backend !== "wasm" && backend !== "webgpu") {
        throw new Error("backend must be auto, wasm or webgpu");
      }
      if (backend === "webgpu" && !await webGpuAvailable()) throw new Error("WebGPU is unavailable in this browser");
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
      ? { name: `${name}.json`, text: this.match.exportLog(requestedSeat(body)) }
      : { name: `${name}.txt`, text: this.match.exportText(requestedSeat(body)) };
  }

  // A WebGPU choice this browser can no longer honour reverts to automatic.
  private async preferences(): Promise<Preferences> {
    const preferences = await this.store.preferences();
    if (preferences.backend === "webgpu" && !await webGpuAvailable()) return this.store.savePreferences({ backend: "auto" });
    return preferences;
  }

  private async preferredBackend(): Promise<Backend> {
    return (await this.preferences()).backend === "webgpu" ? "webgpu" : "wasm";
  }

  // NNUE does not run on WebGPU.
  private conditions(backend: Backend = this.backend): { [key: string]: Json } {
    return {
      operators: { ...this.setup.operators }, leaf_batches: { eat: LEAF_BATCH[backend], nnue: NNUE_LEAF_BATCH },
      match_search_bytes: MATCH_SEARCH_BYTES,
    };
  }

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

  private async prepare(native: HostMatch, backend: Backend, searchers: Map<number, Searcher>): Promise<void> {
    const agents = [...native.seats().entries()].filter(([, seat]) => seat.kind === "agent");
    for (const [identity, seats] of Map.groupBy(agents, ([, actor]) => actor.identity)) {
      const staged = this.setup.models.find((model) => model.actor.payload_sha256 === identity);
      if (!staged) throw new Error(`no staged actor ${identity}`);
      const eat = "graph" in staged;
      const key = eat ? `${identity}:${backend}` : identity;
      let model = this.models.get(key);
      if (!model) {
        model = await openActor(this.engine, staged, this.setup.operators[eat ? "eat" : "nnue"], base, backend);
        this.models.set(key, model);
      }
      if (model.warm) {
        const root = native.root();
        if (root) {
          try { await model.warm(root, this.setup.max_game_plies); }
          finally { root.delete(); }
        }
      }
      for (const [seat] of seats) {
        searchers.set(seat, new Searcher(this.engine, model, this.setup.max_game_plies, seat,
          Math.floor(MATCH_SEARCH_BYTES / agents.length)));
      }
    }
  }

  private persist(gameId: string, log: string): void {
    this.saving = this.saving.then(() => this.store.saveGame(gameId, log)).catch((error) => {
      console.error("archive write failed", error);
    });
  }

  private async install(kind: "new" | "restored", create: () => Promise<[HostMatch, Backend]>): Promise<void> {
    const previous = this.match;
    await previous?.stop();
    await this.saving; // Restoring this game must read its stopped clock.
    const [native, backend] = await create();
    const searchers = new Map<number, Searcher>();
    try {
      // Only a first deal may preview while loading.
      const preview = previous === null && kind === "new";
      if (!preview) await this.prepare(native, backend, searchers);
      this.match = new Match(this.engine, native, searchers, (gameId, log) => this.persist(gameId, log));
      this.matchId += 1;
      this.backend = backend;
      if (preview) await this.prepare(native, backend, searchers);
    } catch (error) {
      this.match = previous;
      for (const searcher of searchers.values()) searcher.close();
      native.delete();
      throw error;
    }
    previous?.dispose();
  }
}

let activeEngine: Engine | null = null;

function errorMessage(error: unknown): string {
  if (activeEngine) return engineError(activeEngine, error).message;
  return error instanceof Error ? error.message : String(error);
}

async function start(): Promise<Host> {
  const [engine, setup, store] = await Promise.all([
    loadEngine(new URL("engine/", base).href),
    loadSetup(base),
    Store.open(),
  ]);
  activeEngine = engine;
  configureRuntime(base);
  return new Host(engine, setup, store);
}

const ready = start();
void ready.catch((error: unknown) => self.postMessage({ fatal: errorMessage(error) }));
// Mutations are serialized, as on the server.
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
