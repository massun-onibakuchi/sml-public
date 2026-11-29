// The color catalog shows palette roles and the board pieces drawn from them.

import { Group, Quaternion, Vector3 } from "three";
import { CARD_PX, drawCardFront, drawGem, Faces } from "../table/faces.ts";
import { BONUS_COLORS, COLORS, type Card, type Color } from "../table/model.ts";
import { readPalette, type Palette } from "../table/palette.ts";
import { Kit } from "../table/pieces.ts";
import { CHIP_STEP } from "../table/layout.ts";
import { Stage, stageBudget } from "../table/stage.ts";
import "../table/table.css";
import "./colors.css";

interface Token {
  token: string;
  role: string;
}

const GROUPS: { title: string; note: string; tokens: Token[] }[] = [
  {
    title: "Room",
    note: "The space around the table, darkest first. Panels sit one step above the page, controls one more.",
    tokens: [
      { token: "ink-0", role: "page" }, { token: "ink-1", role: "panels" }, { token: "ink-2", role: "controls" },
      { token: "ink-3", role: "hover, tracks" }, { token: "line", role: "borders" }, { token: "text", role: "text" },
      { token: "text-muted", role: "secondary text" },
    ],
  },
  {
    title: "Brand",
    note: "LAPIS: ultramarine with pyrite. Primary actions, the player's turn, card backs.",
    tokens: [
      { token: "lapis-900", role: "card backs, start glow" }, { token: "lapis-700", role: "primary buttons, your turn" },
      { token: "lapis-500", role: "primary borders" }, { token: "lapis-300", role: "brand text, thinking" },
      { token: "pyrite", role: "brand gold, human moves" },
    ],
  },
  {
    title: "Signals",
    note: "What the player may do (accent), has chosen (ok), must watch (caution) or did wrong (danger). Each has a ground for banners and pills.",
    tokens: [
      { token: "accent", role: "focus, pickable, card menu frame" }, { token: "ok", role: "selected, ready, taking" },
      { token: "caution", role: "limits, low clock, tokens to give back" }, { token: "danger", role: "errors, giving back" },
      { token: "ok-ground", role: "running" }, { token: "caution-ground", role: "paused, returns" },
      { token: "danger-ground", role: "error toast" }, { token: "info-ground", role: "info toast" },
      { token: "done-ground", role: "finished" },
    ],
  },
  {
    title: "Table and paper",
    note: "Velvet under a warm key light and a cool lapis fill; parchment cards and ivory nobles in one ink.",
    tokens: [
      { token: "felt", role: "felt" }, { token: "felt-lit", role: "felt under the lamp" }, { token: "felt-rim", role: "felt edge, canvas" },
      { token: "light-key", role: "key light" }, { token: "light-fill", role: "fill light" },
      { token: "parchment", role: "card face" }, { token: "parchment-shade", role: "card edge" },
      { token: "noble-face", role: "noble tile" }, { token: "paper-ink", role: "print on paper" },
    ],
  },
];

const GEM_NAMES: Record<Color, string> = {
  white: "Diamond · round brilliant", blue: "Sapphire · pear", green: "Emerald · step cut",
  red: "Ruby · trillion", black: "Onyx · hexagon", gold: "Gold · star (joker)",
};

const el = <K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
};

function swatch(palette: Palette, token: string, role: string): HTMLElement {
  const item = el("figure", "swatch");
  const chip = el("div", "chip");
  chip.style.background = `var(--${token})`;
  const caption = el("figcaption");
  caption.append(el("code", "", `--${token}`), el("span", "value", palette.css(token)), el("span", "role", role));
  item.append(chip, caption);
  return item;
}

function canvasOf(width: number, height: number, draw: (ctx: CanvasRenderingContext2D) => void): HTMLCanvasElement {
  const node = el("canvas");
  node.width = width;
  node.height = height;
  const ctx = node.getContext("2d");
  if (ctx) draw(ctx);
  return node;
}

// A sample card per bonus color: catalog-like costs, for showing the print only.
function sample(bonus: Card["bonus"], index: number): Card {
  const cost = [0, 0, 0, 0, 0];
  cost[(index + 1) % 5] = 3;
  cost[(index + 2) % 5] = 2;
  cost[(index + 4) % 5] = 1;
  return { id: 100 + index, tier: (index % 3) + 1, bonus, prestige: index % 3, cost };
}

function gemSection(palette: Palette): HTMLElement {
  const section = el("section", "gems");
  section.append(el("h2", "", "Gems"), el("p", "note",
    "Each gem has a chip color, a highlight and a shade for depth, the ink that reads on the chip, and a tint for card faces. Its glyph is the outline of its 3D cut, so hue never carries a gem alone."));
  const grid = el("div", "gem-grid");
  COLORS.forEach((color, index) => {
    const card = el("article", "gem");
    card.dataset.testid = `gem-${color}`;
    const badge = canvasOf(120, 120, (ctx) => drawGem(ctx, palette, color, 60, 60, 92, "3"));
    badge.className = "badge";
    const head = el("header");
    head.append(badge, el("h3", "", color), el("p", "muted", GEM_NAMES[color]));
    const tokens = el("div", "tokens");
    for (const [suffix, role] of [["", "chip"], ["-hi", "highlight"], ["-lo", "shade"], ["-ink", "ink on chip"], ...(color === "gold" ? [] : [["-tint", "card tint"]])]) {
      tokens.append(swatch(palette, `gem-${color}${suffix}`, role));
    }
    const aside = el("aside");
    if (color !== "gold") {
      const face = canvasOf(CARD_PX.width, CARD_PX.height, (ctx) => drawCardFront(ctx, palette, sample(color, index)));
      face.className = "face";
      aside.append(face);
    }
    card.append(head, tokens, aside);
    grid.append(card);
  });
  section.append(grid);
  return section;
}

// The board's action surfaces, drawn with the board's own markup and classes: the card menu,
// whose every row is a complete move played when chosen, and the confirm dock beside the
// staged chips, in each of its states.
function actionSection(palette: Palette): HTMLElement {
  const section = el("section", "actions");
  section.dataset.testid = "catalog-actions";
  section.append(el("h2", "", "Action surfaces"), el("p", "note",
    "A move is played where it is chosen. Clicking a card opens its menu beside it: one row per legal payment, in coins, and the reservation with the gold it earns; choosing a row plays it. A take is staged chip by chip over the player's stacks and confirmed from the dock at the right end of the player's plate row, inside the table. Frames carry the signals: accent for what may be chosen, ok for a ready move, caution while tokens must go back."));
  const pips = (counts: number[]) => counts.flatMap((count, color) => (count ? [el("span", `pip c-${COLORS[color]}`, String(count))] : []));
  const move = (verb: string, pay: HTMLElement[], options: { primary?: boolean; disabled?: boolean; hover?: boolean } = {}) => {
    const button = el("button", `move ${options.primary ? "primary" : ""} ${options.hover ? "is-hover" : ""}`);
    button.type = "button";
    button.disabled = options.disabled ?? false;
    const payment = el("span", "pay");
    payment.append(...pay);
    button.append(el("span", "verb", verb), payment);
    return button;
  };
  const menu = el("div", "menu");
  menu.append(
    move("Buy", pips([1, 1, 0, 0, 0, 1]), { primary: true, hover: true }),
    move("Buy", pips([1, 1, 1, 0, 0, 0]), { primary: true }),
    move("Reserve", [el("span", "pip c-gold", "+1")]),
  );
  const unaffordable = el("div", "menu");
  unaffordable.append(move("Buy", [], { primary: true, disabled: true }),
    el("div", "why", "Not affordable with your tokens and bonuses."), move("Reserve", [el("span", "pip c-gold", "+1")]));
  const dock = (state: string, label: string, ready: boolean) => {
    const node = el("div", `table-dock ${state}`);
    const ok = el("button", "primary", label);
    ok.disabled = !ready;
    node.append(ok, el("button", "cancel", "✕"));
    return node;
  };
  const sample = (title: string, body: HTMLElement[], tokens: Token[]) => {
    const card = el("article", "action");
    const stage = el("div", "action-stage");
    stage.append(...body);
    const roles = el("div", "swatches");
    for (const { token, role } of tokens) roles.append(swatch(palette, token, role));
    card.append(el("h3", "", title), stage, roles);
    return card;
  };
  const grid = el("div", "action-grid");
  grid.append(
    sample("Card menu", [menu, unaffordable], [
      { token: "ink-2", role: "menu ground" }, { token: "accent", role: "menu frame" },
      { token: "lapis-700", role: "buy: a payment" }, { token: "ok", role: "move under the pointer" },
      { token: "gem-gold", role: "gold a reservation earns" }, { token: "text-muted", role: "why a move is closed" },
    ]),
    sample("Confirm dock", [dock("", "Keep picking", false), dock("returning", "Give back 1", false), dock("ready", "Confirm", true)], [
      { token: "line", role: "picking" }, { token: "caution", role: "tokens to give back" },
      { token: "caution-ground", role: "what is missing" }, { token: "ok", role: "ready to confirm" },
      { token: "lapis-700", role: "confirm" }, { token: "text-muted", role: "cancel" },
    ]),
  );
  section.append(grid);
  return section;
}

// The 3D pieces as the table draws them: a stack of each gem, cards of each bonus, a noble
// and a deck, lit like the table.
async function shelf(palette: Palette, host: HTMLElement): Promise<void> {
  const canvas = el("canvas", "shelf-canvas");
  host.append(canvas);
  const stage = new Stage(canvas, palette, stageBudget());
  const faces = new Faces(palette, Math.min(8, stage.renderer.capabilities.getMaxAnisotropy()));
  const kit = await Kit.load("pieces.glb", palette, faces);
  stage.setFelt(kit.feltTexture(1024));
  const put = (root: Group, x: number, z: number, y = 0, scale = 1) => {
    root.position.set(x, y, z);
    root.scale.setScalar(scale);
    stage.scene.add(root);
  };
  COLORS.forEach((_, color) => {
    for (let k = 0; k < 3; k += 1) put(kit.chip(color), (color - 2.5) * 1.1, -1.4, k * CHIP_STEP);
  });
  BONUS_COLORS.forEach((color, index) => put(kit.card(sample(color, index), 1), (index - 2) * 1.12, 0.6));
  const noble = kit.noble({ id: 0, prestige: 3, requirements: [3, 3, 3, 0, 0] });
  put(noble, 3.4, 0.6);
  const deck = kit.deck(2);
  deck.setCount(24);
  deck.root.quaternion.copy(new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), 0.08));
  put(deck.root, -3.4, 0.6);
  const bounds = { minX: -4, maxX: 4, minZ: -1.9, maxZ: 1.35 };
  const resize = () => {
    stage.resize(host.clientWidth, host.clientHeight);
    stage.frame(bounds, "wide");
  };
  new ResizeObserver(resize).observe(host);
  resize();
}

function main(): void {
  const palette = readPalette();
  const root = document.getElementById("catalog");
  if (!root) return;
  root.append(gemSection(palette), actionSection(palette));
  const shelfSection = el("section", "shelf");
  const shelfHost = el("div", "shelf-host");
  shelfSection.append(el("h2", "", "Pieces"), el("p", "note", "The 3D table's pieces in the board's colors."), shelfHost);
  root.append(shelfSection);
  for (const group of GROUPS) {
    const section = el("section", "group");
    const grid = el("div", "swatches");
    for (const { token, role } of group.tokens) grid.append(swatch(palette, token, role));
    section.append(el("h2", "", group.title), el("p", "note", group.note), grid);
    root.append(section);
  }
  shelf(palette, shelfHost).catch(() => {
    shelfHost.textContent = "The 3D pieces could not be displayed on this device.";
  });
}

main();
