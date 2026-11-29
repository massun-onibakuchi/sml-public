// The 3D table's DOM layer, element by element: a proxy button over each piece a player
// can act on, labels for counts, and a plate per seat. Proxies carry the 2D board's names
// (test IDs, `data-card`, `pickable`), so keyboard, screen readers and tests act through the
// board's own callbacks, which a proxy's click hands to `onAct`.

import { CARD_HEIGHT } from "../../pieces/pieces.mjs";
import { CHIP_STEP, hoverHeight, LAYER, type Arrangement, type Layout, type Pose } from "./layout.ts";
import { COLORS, type Act, type Card, type Seat, type TableModel } from "./model.ts";
import type { Box, Overlay } from "./overlay.ts";

const DECK_CARD = 0.0065;

// The words of a per-color count vector: "2 blue, 1 gold" (the 2D board's `tokenWords`).
const countWords = (counts: readonly number[]) =>
  counts.map((count, index) => (count ? `${count} ${COLORS[index]}` : "")).filter(Boolean).join(", ");

const cardLabel = (card: Card) =>
  `Tier ${card.tier} ${card.bonus} card #${card.id}, ${card.prestige} points, costs ${countWords(card.cost)}`;

export class Proxies {
  // What each proxy acts on, and what each buyable card's proxy would pay, from the latest model.
  readonly acts = new Map<string, Act>();
  readonly payments = new Map<string, number[]>();
  private layout!: Layout;
  private arrangement: Arrangement = "wide";

  constructor(private readonly overlay: Overlay, private readonly onAct: (key: string, node: HTMLElement) => void) {}

  private proxy(key: string, testid: string, label: string, options: { parent?: HTMLElement; button?: boolean } = {}): HTMLElement {
    const button = options.button ?? true;
    const node = this.overlay.claim(key, () => {
      const made = document.createElement(button ? "button" : "div");
      if (made instanceof HTMLButtonElement) {
        made.type = "button";
        made.addEventListener("click", () => this.onAct(key, made));
      }
      return made;
    }, { parent: options.parent });
    node.dataset.testid = testid;
    node.setAttribute("aria-label", label);
    node.title = label;
    return node;
  }

  // A stack's count: beside it on a wide table, below it on a phone, where stacks stand
  // closer than a label is wide.
  private count(key: string, text: string, pose: Pose, scale: number, classes: string): void {
    const wide = this.arrangement === "wide";
    const anchor = wide
      ? { x: pose.x + 0.42 * scale, z: pose.z, halfX: 0, halfZ: 0, height: 0.05 }
      : { x: pose.x, z: pose.z + 0.4 * scale, halfX: 0, halfZ: 0, height: 0 };
    this.label(key, text, anchor, `tl-count ${wide ? "tl-side" : "tl-below"} ${classes}`, { spoken: "" });
  }

  // A label's visible text, and what a screen reader says for it when the text alone is
  // ambiguous (whose, which color); an empty `spoken` leaves it to the proxy it annotates.
  private label(key: string, text: string, box: Box, className: string, options: { testid?: string; spoken?: string } = {}): HTMLElement {
    const node = this.overlay.claim(key, () => {
      const made = document.createElement("div");
      const shown = document.createElement("span");
      shown.setAttribute("aria-hidden", "true");
      made.append(Object.assign(document.createElement("span"), { className: "sr-only" }), shown);
      return made;
    }, { point: true });
    node.className = `table-label ${className}`;
    if (options.testid) node.dataset.testid = options.testid;
    node.toggleAttribute("aria-hidden", options.spoken === "");
    const [spoken, shown] = node.children;
    spoken.textContent = options.spoken ?? text;
    shown.textContent = text;
    this.overlay.place(key, box);
    return node;
  }

  // Claims, labels and places every element for `model`, dropping the rest.
  sync(model: TableModel, layout: Layout, arrangement: Arrangement): void {
    this.layout = layout;
    this.arrangement = arrangement;
    this.acts.clear();
    this.payments.clear();
    const overlay = this.overlay;
    overlay.begin();

    model.bank.forEach((stack, color) => {
      const key = `bank:${color}`;
      const pose = layout.bank(color);
      const node = this.proxy(key, `bank-${stack.color}`, `${stack.color}: ${stack.held} in the bank`);
      node.className = `table-proxy is-chip ${stack.pickable ? "pickable" : stack.blocked ? "blocked" : ""}`;
      this.acts.set(key, stack.act);
      // The settled stack only: lifted chips hover over the next stack's place on screen.
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.34, halfZ: 0.34, height: Math.max(1, stack.count) * CHIP_STEP });
      const text = stack.taking ? `${stack.count} +${stack.taking}` : String(stack.count);
      this.count(`bank-count:${color}`, text, pose, 1, stack.taking ? "tl-taking" : "");
    });

    for (const deck of model.decks) {
      const key = `deck:${deck.tier}`;
      const pose = layout.deck(deck.tier);
      const node = this.proxy(key, `deck-${deck.tier}`, `Tier ${deck.tier} deck: ${deck.count} cards`);
      node.className = `table-proxy is-card ${deck.selected ? "selected" : ""}`;
      if (node instanceof HTMLButtonElement) node.disabled = !deck.enabled;
      this.acts.set(key, deck.act);
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.5, halfZ: CARD_HEIGHT / 2, height: deck.count * DECK_CARD });
      this.label(`deck-count:${deck.tier}`, String(deck.count),
        { x: pose.x, z: pose.z, halfX: 0, halfZ: 0, height: deck.count * DECK_CARD + 0.01 }, "tl-count tl-deck", { spoken: "" });
    }

    for (const slot of model.market) {
      if (!slot.card) continue;
      const key = `market:${slot.slot}`;
      const pose = layout.market(slot.slot);
      const node = this.proxy(key, `market-${slot.slot}`, cardLabel(slot.card));
      node.className = `table-proxy is-card ${slot.selected ? "selected" : ""} ${slot.payment ? "buyable" : ""}`;
      node.dataset.card = String(slot.card.id);
      if (slot.act) this.acts.set(key, slot.act);
      if (slot.payment) this.payments.set(key, slot.payment);
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.5, halfZ: CARD_HEIGHT / 2, height: 0.02 });
    }

    for (const slot of model.nobles) {
      if (!slot.noble) continue;
      const key = `noble:${slot.slot}`;
      const pose = layout.noble(slot.slot);
      const needs = countWords(slot.noble.requirements);
      const node = this.proxy(key, `noble-${slot.slot}`, `Noble #${slot.noble.id}, ${slot.noble.prestige} points, visits ${needs} cards`);
      node.className = `table-proxy is-noble ${slot.pickable ? "pickable" : ""} ${slot.picked ? "picked" : ""}`;
      node.dataset.noble = String(slot.noble.id);
      this.acts.set(key, slot.act);
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.5 * pose.scale, halfZ: 0.5 * pose.scale, height: 0.06 });
    }

    for (const seat of model.seats) this.seat(model, seat);

    // Pending chips hover over the shown seat's stacks until confirmed, chips given back below
    // chips taken; touching one undoes it. Claimed last, so they sit above the stacks.
    const shown = model.seats[model.shownSeat];
    const zone = layout.zone(model.shownSeat);
    shown.tokens.forEach((count, color) => {
      const giving = shown.giving[color];
      if (!giving || !shown.keep) return;
      const keep = shown.keep;
      const key = `giving:${color}`;
      const pose = zone.chips(color);
      const s = zone.scale;
      const settled = count - giving;
      const node = this.proxy(key, `giving-${COLORS[color]}`, `Keep a ${COLORS[color]} token you were giving back`);
      node.className = "table-proxy is-chip giving";
      this.acts.set(key, (target) => keep(color, target));
      overlay.place(key, {
        x: pose.x, z: pose.z, halfX: 0.34 * s, halfZ: 0.34 * s,
        bottom: hoverHeight(settled, 0) * s, height: (hoverHeight(settled, giving - 1) + CHIP_STEP) * s,
      });
    });
    model.bank.forEach((stack, color) => {
      if (!stack.taking) return;
      const key = `taking:${color}`;
      const pose = zone.chips(color);
      const s = zone.scale;
      const settled = shown.tokens[color] - shown.giving[color];
      const level = shown.giving[color];
      const node = this.proxy(key, `taking-${stack.color}`, `Put a taken ${stack.color} token back in the bank`);
      node.className = "table-proxy is-chip taking";
      this.acts.set(key, stack.putBack);
      overlay.place(key, {
        x: pose.x, z: pose.z, halfX: 0.34 * s, halfZ: 0.34 * s,
        bottom: hoverHeight(settled, level) * s, height: (hoverHeight(settled, level + stack.taking - 1) + CHIP_STEP) * s,
      });
    });
    this.dock(model);
    overlay.end();
    overlay.layout();
  }

  // The draft's confirmation inside the table, on the shown seat's plate row: the plate's
  // line, kept below the seat's holdings, holds the seat's plate at its left end and the dock
  // at its right, under the gold stack and the bank, so it never covers a stack and the table
  // keeps its size. A phone confirms from the composer pinned to the screen instead.
  private dock(model: TableModel): void {
    const confirm = model.confirm;
    if (!confirm || this.arrangement !== "wide") return;
    const zone = this.layout.zone(model.shownSeat);
    const node = this.overlay.claim("dock", () => {
      const made = document.createElement("div");
      const button = (key: string, testid: string, className: string) => {
        const item = Object.assign(document.createElement("button"), { type: "button", className });
        item.dataset.testid = testid;
        item.addEventListener("click", () => this.onAct(key, item));
        return item;
      };
      const cancel = button("dock:cancel", "table-cancel", "cancel");
      cancel.textContent = "✕";
      cancel.title = "Cancel the move";
      cancel.setAttribute("aria-label", "Cancel the move");
      made.append(button("dock:confirm", "table-confirm", "primary"), cancel);
      return made;
    }, { point: true, contain: true });
    node.className = `table-dock ${confirm.ready ? "ready" : confirm.returning ? "returning" : ""}`;
    const ok = node.firstElementChild as HTMLButtonElement;
    ok.textContent = confirm.label;
    ok.disabled = !confirm.ready;
    ok.title = confirm.hint;
    this.acts.set("dock:confirm", () => confirm.act());
    this.acts.set("dock:cancel", () => confirm.cancel());
    this.overlay.place("dock", { x: zone.bounds.maxX, z: zone.plate.z, halfX: 0, halfZ: 0, height: 0 });
  }

  private seat(model: TableModel, seat: Seat): void {
    const zone = this.layout.zone(seat.seat);
    const overlay = this.overlay;
    const s = zone.scale;
    const id = seat.seat;

    const plate = this.overlay.claim(`plate:${id}`, () => {
      const made = document.createElement("div");
      made.innerHTML = '<span class="name"></span><span class="tags"></span><span class="prestige"><b></b> pts</span><span class="tokens"></span>';
      return made;
    }, { point: true });
    plate.className = `table-plate ${zone.plate.below ? "is-below" : ""} ${seat.active ? "is-active" : ""} ${model.winners.includes(id) ? "is-winner" : ""}`;
    plate.dataset.testid = `player-${id}`;
    plate.querySelector(".name")!.textContent = seat.name;
    const tags = plate.querySelector(".tags")!;
    tags.replaceChildren();
    if (seat.first) tags.append(Object.assign(document.createElement("span"), { className: "tag", textContent: "first player" }));
    if (seat.active) {
      // Label a live agent turn "thinking"; label reviewed turns "to move".
      const thinking = !seat.human && model.live && model.thinking();
      tags.append(Object.assign(document.createElement("span"), {
        className: `tag turn ${thinking ? "thinking" : ""}`, textContent: thinking ? "thinking" : "to move",
      }));
    }
    const prestige = plate.querySelector<HTMLElement>(".prestige")!;
    prestige.dataset.testid = `p${id}-prestige`;
    prestige.querySelector("b")!.textContent = String(seat.prestige);
    const total = seat.tokens.reduce((sum, count) => sum + count, 0);
    const tokens = plate.querySelector<HTMLElement>(".tokens")!;
    tokens.dataset.testid = `p${id}-token-total`;
    tokens.textContent = `${total} / 10`;
    tokens.classList.toggle("full", total >= 10);
    overlay.place(`plate:${id}`, { x: zone.plate.x, z: zone.plate.z, halfX: 0, halfZ: 0, height: 0 });

    seat.tokens.forEach((count, color) => {
      const key = `chips:${id}:${color}`;
      const pose = zone.chips(color);
      const node = this.proxy(key, `p${id}-token-${COLORS[color]}`, `${seat.name}: ${count} ${COLORS[color]}`);
      node.className = `table-proxy is-chip ${seat.returning && count > 0 ? "pickable" : ""}`;
      if (seat.giveBack) {
        const giveBack = seat.giveBack;
        this.acts.set(key, (target) => giveBack(color, target));
      }
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.34 * s, halfZ: 0.34 * s, height: Math.max(1, count - seat.giving[color]) * CHIP_STEP * s });
      const giving = seat.giving[color];
      this.count(`chips-count:${id}:${color}`, giving ? `${count} −${giving}` : String(count), pose, s,
        `tl-small ${giving ? "tl-giving" : ""} ${count ? "" : "tl-zero"}`);
      if (color < 5) {
        // Every bonus is named for screen readers; only the ones held show.
        const bonus = seat.bonuses[color];
        const first = zone.card(color, 0, 1);
        this.label(`bonus:${id}:${color}`, `+${bonus}`,
          { x: first.x, z: first.z - (CARD_HEIGHT / 2) * s, halfX: 0, halfZ: 0, height: 0.02 },
          `tl-bonus tl-${COLORS[color]} ${bonus ? "" : "tl-zero"}`,
          { testid: `p${id}-bonus-${COLORS[color]}`, spoken: `${seat.name}: ${bonus} ${COLORS[color]} bonus` });
      }
    });

    const reserves = overlay.group(`reserves:${id}`, `p${id}-reserves`);
    seat.reserves.forEach((reserve, k) => {
      const key = `reserve:${id}:${k}`;
      const peeking = reserve.blind && reserve.selected;
      const pose = zone.reserve(k, peeking);
      const face = reserve.blind && !reserve.selected ? null : reserve.card;
      const label = face ? (reserve.blind ? `${cardLabel(face)}. Hide card.` : `Market reserve: ${cardLabel(face)}`)
        : `Blind reserve · tier ${reserve.tier}. ${seat.own ? "Peek privately" : "Only its owner can peek"}.`;
      const node = this.proxy(key, `p${id}-reserve-${reserve.slot ?? k}`, label, { parent: reserves });
      node.className = `table-proxy is-card ${peeking ? "peeking" : ""} ${reserve.selected ? "selected" : ""}`;
      if (face) node.dataset.card = String(face.id);
      else delete node.dataset.card;
      if (reserve.act) this.acts.set(key, reserve.act);
      if (reserve.payment) this.payments.set(key, reserve.payment);
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.5 * s, halfZ: (CARD_HEIGHT / 2) * s, height: pose.y + LAYER, yaw: pose.yaw });
    });

    const nobles = overlay.group(`nobles:${id}`, `p${id}-nobles`);
    seat.nobles.forEach((noble, k) => {
      const key = `held-noble:${id}:${k}`;
      const pose = zone.noble(k);
      const node = this.proxy(key, `p${id}-noble-${k}`, `Noble #${noble.id}, ${noble.prestige} points`, { parent: nobles, button: false });
      node.className = "table-proxy is-noble held";
      node.dataset.noble = String(noble.id);
      overlay.place(key, { x: pose.x, z: pose.z, halfX: 0.5 * s, halfZ: 0.5 * s, height: pose.y + 0.06 });
    });
  }
}
