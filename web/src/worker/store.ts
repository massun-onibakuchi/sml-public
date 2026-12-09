// Browser storage: every started game's full log and the player's preferences.

import { engineError, type Engine } from "./engine.js";
import type { Backend, BackendPreference } from "./inference.js";
import { LOG_CONTRACT } from "./match.js";

export interface Preferences {
  backend: BackendPreference;
  table: "3d" | "2d";
  effects: boolean;
}

export interface PreferencesView extends Preferences {
  webgpu: boolean;
  active_backend: Backend | null;
}

// Preferences added later read as defaults in older records.
const DEFAULT_PREFERENCES: Preferences = { backend: "auto", table: "3d", effects: true };

function request<T>(operation: IDBRequest<T>): Promise<T> {
  const { promise, resolve, reject } = Promise.withResolvers<T>();
  operation.onsuccess = () => resolve(operation.result);
  operation.onerror = () => reject(operation.error);
  return promise;
}

// Version 2 drops v1's upload queue and per-browser ID, resetting preferences.
function openDatabase(): Promise<IDBDatabase> {
  const opening = indexedDB.open("sml-web", 2);
  opening.onupgradeneeded = () => {
    const db = opening.result;
    if (!db.objectStoreNames.contains("games")) db.createObjectStore("games", { keyPath: "game_id" });
    if (db.objectStoreNames.contains("preferences")) opening.transaction!.objectStore("preferences").clear();
    else db.createObjectStore("preferences");
    if (db.objectStoreNames.contains("uploads")) db.deleteObjectStore("uploads");
  };
  return request(opening);
}

export class Store {
  private constructor(private readonly db: IDBDatabase) {}

  static async open(): Promise<Store> {
    return new Store(await openDatabase());
  }

  private async transaction<T>(
    names: string[], body: (transaction: IDBTransaction) => Promise<T>,
  ): Promise<T> {
    const transaction = this.db.transaction(names, "readwrite");
    const committed = Promise.withResolvers<void>();
    transaction.oncomplete = () => committed.resolve();
    transaction.onerror = () => committed.reject(transaction.error);
    transaction.onabort = () => committed.reject(transaction.error);
    const [result] = await Promise.all([body(transaction), committed.promise]);
    return result;
  }

  private async run<T>(name: string, mode: IDBTransactionMode, body: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
    if (mode === "readonly") return request(body(this.db.transaction(name).objectStore(name)));
    return this.transaction([name], (transaction) => request(body(transaction.objectStore(name))));
  }

  async preferences(): Promise<Preferences> {
    return this.transaction(["preferences"], async (transaction) => {
      const store = transaction.objectStore("preferences");
      const stored = await request(store.get("preferences")) as Partial<Preferences> | undefined;
      if (stored) return { ...DEFAULT_PREFERENCES, ...stored };
      await request(store.put(DEFAULT_PREFERENCES, "preferences"));
      return DEFAULT_PREFERENCES;
    });
  }

  async savePreferences(update: Partial<Preferences>): Promise<Preferences> {
    return this.transaction(["preferences"], async (transaction) => {
      const store = transaction.objectStore("preferences");
      const stored = await request(store.get("preferences")) as Partial<Preferences> | undefined;
      const preferences = { ...DEFAULT_PREFERENCES, ...stored, ...update };
      await request(store.put(preferences, "preferences"));
      return preferences;
    });
  }

  // Earlier-schema games keep their records and list unreadable.
  async saveGame(gameId: string, log: string): Promise<void> {
    await this.run("games", "readwrite", (store) => store.put({ game_id: gameId, log }));
  }

  async loadGame(gameId: string): Promise<string> {
    const record = await this.run("games", "readonly", (store) => store.get(gameId)) as StoredGame | undefined;
    if (!record) throw new Error(`no archived game ${gameId}`);
    if (typeof record.log !== "string") throw new Error(`not a ${LOG_CONTRACT} log`);
    return record.log;
  }

  async games(): Promise<StoredGame[]> {
    return await this.run("games", "readonly", (store) => store.getAll()) as StoredGame[];
  }
}

interface StoredGame {
  game_id: string;
  log?: unknown;
}

// The native listing the localhost archive serves, newest first.
export function listing(engine: Engine, games: StoredGame[]): string {
  const entries: string[] = [];
  const summaries: string[] = [];
  for (const game of [...games].sort((left, right) => (left.game_id < right.game_id ? 1 : -1))) {
    try {
      if (typeof game.log !== "string") throw new Error(`not a ${LOG_CONTRACT} log`);
      const summary = engine.logSummary(game.log, LOG_CONTRACT);
      entries.push(summary);
      summaries.push(summary);
    } catch (error) {
      entries.push(JSON.stringify({ game_id: game.game_id, unreadable: engineError(engine, error).message }));
    }
  }
  return `{"games":[${entries.join(",")}],"records":${engine.archiveRecords(`[${summaries.join(",")}]`)}}`;
}
