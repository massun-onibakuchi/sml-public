import "./table.css";
import { board, type TableView } from "./model.ts";
import { Effects } from "./sound.ts";

interface TablePreferences {
  table: "3d" | "2d";
  effects: boolean;
}

const sheet = Object.assign(document.createElement("link"), { rel: "stylesheet", href: new URL("table3d.css", import.meta.url).href });
document.head.append(sheet);

const effects = new Effects();
let view: TableView | null = null;
let mounting: Promise<void> | null = null;
// Every switch is a new request; a 3D table that finishes loading under a later request (the
// player switched back to 2D meanwhile) is discarded, not installed.
let request = 0;
let mountRequest = 0;

// WebGL 2 without a major performance caveat: software rendering would slow the device the
// search runs on, so it gets the 2D table.
function capable(): string | null {
  const probe = document.createElement("canvas");
  const context = probe.getContext("webgl2", { failIfMajorPerformanceCaveat: true });
  if (!context) return "this browser cannot draw 3D with its graphics hardware";
  context.getExtension("WEBGL_lose_context")?.loseContext();
  return null;
}

async function preferences(): Promise<TablePreferences> {
  const stored = await board.api("/api/preferences");
  const table = stored && typeof stored === "object" && "table" in stored && stored.table === "2d" ? "2d" : "3d";
  const sound = stored && typeof stored === "object" && "effects" in stored ? stored.effects !== false : true;
  return { table, effects: sound };
}

async function show3d(): Promise<void> {
  request += 1;
  if (view) return;
  mountRequest = request;
  if (mounting) return mounting;
  const reason = capable();
  if (reason) {
    board.toast(`Showing the 2D board: ${reason}.`, "info");
    return;
  }
  mounting = (async () => {
    try {
      // Loaded on first use, not imported: three.js (most of the 3D table's bytes) then never
      // downloads for players on the 2D board or devices that cannot draw 3D.
      const { Table3d } = await import("./table.ts");
      const table = await Table3d.create(board.boardTable.host(), effects, "pieces.glb", () => {
        board.toast("The graphics context was lost; showing the 2D board.", "info");
        hide3d();
      });
      if (mountRequest !== request) {
        table.dispose();
        return;
      }
      view = table;
      board.boardTable.install(table);
    } catch (error) {
      console.error(error);
      board.toast(`Showing the 2D board: the 3D table failed to start (${error instanceof Error ? error.message : error}).`, "info");
    } finally {
      mounting = null;
      syncSwitch();
    }
  })();
  return mounting;
}

function hide3d(): void {
  request += 1;
  if (!view) return;
  board.boardTable.remove(view);
  view = null;
  syncSwitch();
}

const CUBE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>';
const SPEAKER = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9h4l5-4v14l-5-4H4z" fill="currentColor"/><path class="waves" d="M16 9a4 4 0 0 1 0 6 M18.5 6.5a7.5 7.5 0 0 1 0 11" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';

let dimension: HTMLButtonElement;
let sound: HTMLButtonElement;

function syncSwitch(): void {
  dimension.setAttribute("aria-pressed", String(view !== null));
  dimension.title = view ? "Showing the 3D table: switch to the 2D board" : "Showing the 2D board: switch to the 3D table";
  sound.setAttribute("aria-pressed", String(effects.enabled));
  sound.title = effects.enabled ? "Sound and vibration on" : "Sound and vibration off";
  sound.hidden = view === null;
  if (view) board.boardTable.host().append(sound);
}

function installSwitches(): void {
  const settings = document.getElementById("btn-settings");
  if (!settings) return;
  dimension = Object.assign(document.createElement("button"), { type: "button", className: "table-switch", innerHTML: `${CUBE}<span>3D</span>` });
  dimension.dataset.testid = "btn-table-3d";
  sound = Object.assign(document.createElement("button"), { type: "button", className: "table-switch sound table-corner", innerHTML: SPEAKER });
  sound.dataset.testid = "btn-table-sound";
  sound.setAttribute("aria-label", "Sound and vibration");
  settings.before(dimension);
  dimension.addEventListener("click", () => {
    // While the 3D table loads, the switch follows what the player last asked for.
    const showing = mounting ? mountRequest === request : view !== null;
    const next = showing ? "2d" : "3d";
    void board.api("/api/preferences", { table: next }).catch((error: unknown) => console.error(error));
    if (next === "3d") void show3d();
    else hide3d();
  });
  sound.addEventListener("click", () => {
    effects.enabled = !effects.enabled;
    if (effects.enabled) effects.unlock();
    void board.api("/api/preferences", { effects: effects.enabled }).catch((error: unknown) => console.error(error));
    syncSwitch();
  });
  syncSwitch();
}

async function main(): Promise<void> {
  installSwitches();
  const chosen = await preferences();
  effects.enabled = chosen.effects;
  syncSwitch();
  if (chosen.table === "3d") await show3d();
}

void main().catch((error: unknown) => console.error(error));
