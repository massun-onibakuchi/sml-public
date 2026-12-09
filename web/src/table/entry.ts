import "./table.css";
import type { PreferencesView } from "../worker/store.ts";
import { board, type TableView } from "./model.ts";
import { Effects } from "./sound.ts";

const sheet = Object.assign(document.createElement("link"), { rel: "stylesheet", href: new URL("table3d.css", import.meta.url).href });
document.head.append(sheet);

const effects = new Effects();
let view: TableView | null = null;
let mounting: Promise<void> | null = null;
let wants3d = false;

// Software rendering would slow the device the search runs on.
function capable(): string | null {
  const probe = document.createElement("canvas");
  const context = probe.getContext("webgl2", { failIfMajorPerformanceCaveat: true });
  if (!context) return "this browser cannot draw 3D with its graphics hardware";
  context.getExtension("WEBGL_lose_context")?.loseContext();
  return null;
}

async function show3d(): Promise<void> {
  wants3d = true;
  if (view) return;
  if (mounting) return mounting;
  const reason = capable();
  if (reason) {
    wants3d = false;
    board.toast(`Showing the 2D board: ${reason}.`, "info");
    return;
  }
  mounting = (async () => {
    try {
      // Dynamic import: three.js never downloads for the 2D board.
      const { Table3d } = await import("./table.ts");
      const table = await Table3d.create(board.boardTable.host(), effects, "pieces.glb", () => {
        board.toast("The graphics context was lost; showing the 2D board.", "info");
        hide3d();
      });
      if (!wants3d) {
        table.dispose();
        return;
      }
      view = {
        render: (model) => table.render(model),
        dispose() {
          view = null;
          wants3d = false;
          table.dispose();
          syncSwitch();
        },
      };
      board.boardTable.install(view);
    } catch (error) {
      if (view) hide3d();
      else wants3d = false;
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
  wants3d = false;
  if (view) board.boardTable.remove(view);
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
    const next = wants3d ? "2d" : "3d";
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
  const chosen = await board.api("/api/preferences") as PreferencesView;
  effects.enabled = chosen.effects;
  syncSwitch();
  if (chosen.table === "3d") await show3d();
}

void main().catch((error: unknown) => console.error(error));
