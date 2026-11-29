// The 3D table: draws the board's table model with three.js and answers touch with motion,
// sound and the board's own callbacks. Pieces keep their identity between models, so a move
// is seen travelling: chips fly between bank and hands, cards slide from the market, refills
// flip off their deck and nobles walk to their host. Each frame is drawn only while
// something moves (stage.ts).

import { Euler, Group, Quaternion, Vector3, type BufferGeometry, type Mesh, type MeshBasicMaterial } from "three";
import { Faces } from "./faces.ts";
import { CHIP_STEP, LAYER, computeLayout, hoverHeight, type Arrangement, type Layout, type Pose, type TableShape } from "./layout.ts";
import { BONUS_COLORS, COLORS, type Card, type Seat, type TableModel, type TableView } from "./model.ts";
import { Flight, Spring, type Placement } from "./motion.ts";
import { Overlay } from "./overlay.ts";
import { Proxies } from "./proxies.ts";
import { readPalette } from "./palette.ts";
import { Kit, type Signal } from "./pieces.ts";
import type { Effects, Cue } from "./sound.ts";
import { Stage, stageBudget } from "./stage.ts";

type Kind = "card" | "noble" | "chip" | "deck";

interface Piece {
  kind: Kind;
  root: Group;
  rest: Placement;
  shown: Placement;
  flight: Flight | null;
  hover: Spring;
  press: Spring;
  lift: Spring;
  tiltX: Spring;
  tiltZ: Spring;
  glow: Spring;
  shake: number;
  halo: Mesh<BufferGeometry, MeshBasicMaterial> | null;
  setCount: ((count: number) => void) | null;
}

// A card's place in the coming model.
interface CardPlace {
  card: Card | null;
  tier: number;
  faceDown?: boolean;
  pose: Pose;
  seat: number | null;
  signal: Signal | null;
  lift: number;
}

const FLIP = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI);
const HALO_OPACITY = 0.85;
// Scratch rotations for composing transforms each frame.
const lean = new Euler();
const leanQuaternion = new Quaternion();

// Identifiable cards travel by ID; an anonymous back stays with its slot, or
// with its tier and rank when viewed from a hand with no public slot numbers.
const reserveKeys = (seat: Seat): string[] => {
  const hidden = new Map<number, number>();
  return seat.reserves.map((reserve) => {
    if (reserve.card) return `card:${reserve.card.id}`;
    if (reserve.slot !== undefined) return `hidden:${seat.seat}:slot:${reserve.slot}:${reserve.tier}`;
    const rank = hidden.get(reserve.tier) ?? 0;
    hidden.set(reserve.tier, rank + 1);
    return `hidden:${seat.seat}:${reserve.tier}:${rank}`;
  });
};

const placement = (pose: Pose, faceDown = false): Placement => {
  const quaternion = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), pose.yaw);
  if (faceDown) quaternion.multiply(FLIP);
  const y = pose.y + (faceDown ? LAYER * pose.scale : 0);
  return { position: new Vector3(pose.x, y, pose.z), quaternion, scale: pose.scale };
};

const copyPlacement = (from: Placement): Placement => ({
  position: from.position.clone(), quaternion: from.quaternion.clone(), scale: from.scale,
});

const samePlacement = (a: Placement, b: Placement) =>
  a.position.distanceToSquared(b.position) < 1e-8 && Math.abs(a.quaternion.angleTo(b.quaternion)) < 1e-5 && Math.abs(a.scale - b.scale) < 1e-6;

export class Table3d implements TableView {
  private readonly canvas: HTMLCanvasElement;
  private readonly overlay: Overlay;
  private readonly pieces = new Map<string, Piece>();
  private readonly stacks = new Map<string, Piece[]>();
  private readonly moving = new Set<Piece>();
  private readonly proxies: Proxies;
  // Which piece answers each proxy's touch, and the chips now previewing a price.
  private readonly targets = new Map<string, Piece>();
  private previewing: Piece[] = [];
  private readonly cues = new Set<Cue>();
  private readonly tallQuery = matchMedia("(max-width: 900px)");
  private readonly reducedQuery = matchMedia("(prefers-reduced-motion: reduce)");
  private readonly resizeObserver: ResizeObserver;
  private layout: Layout | null = null;
  private shape: TableShape | null = null;
  private arrangement: Arrangement = "wide";
  private model: TableModel | null = null;
  private rejected = false;
  private drag: { id: number; x: number; y: number } | null = null;

  private constructor(
    private readonly host: HTMLElement,
    private readonly stage: Stage,
    private readonly kit: Kit,
    private readonly effects: Effects,
  ) {
    this.canvas = stage.canvas;
    this.overlay = new Overlay(host, stage);
    this.proxies = new Proxies(this.overlay, (key, node) => this.act(key, node));
    stage.onView = () => this.overlay.layout();
    stage.searching = () => this.model?.thinking() ?? false;
    stage.add((dt) => this.step(dt));
    stage.setFelt(kit.feltTexture(1024));
    this.listen();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.tallQuery.addEventListener("change", this.rearrange);
    this.reducedQuery.addEventListener("change", this.reduce);
  }

  // Builds the table in `host`; throws when WebGL or the pieces are unavailable.
  // `onLost` hears a lost GPU context, which this view does not recover from.
  static async create(host: HTMLElement, effects: Effects, piecesUrl: string, onLost: () => void): Promise<Table3d> {
    const canvas = document.createElement("canvas");
    canvas.className = "table-canvas";
    canvas.setAttribute("aria-hidden", "true");
    canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      onLost();
    });
    host.append(canvas);
    let stage: Stage | null = null;
    try {
      const palette = readPalette();
      stage = new Stage(canvas, palette, stageBudget());
      const anisotropy = Math.min(8, stage.renderer.capabilities.getMaxAnisotropy());
      const kit = await Kit.load(piecesUrl, palette, new Faces(palette, anisotropy));
      return new Table3d(host, stage, kit, effects);
    } catch (error) {
      stage?.dispose();
      canvas.remove();
      throw error;
    }
  }

  render(model: TableModel | null): void {
    const previous = this.model;
    this.model = model;
    if (!model) {
      for (const key of [...this.pieces.keys()]) this.removePiece(key);
      for (const stack of this.stacks.values()) for (const chip of stack) this.discard(chip);
      this.stacks.clear();
      this.overlay.begin();
      this.overlay.end();
      this.stage.invalidate();
      return;
    }
    const reshaped = !previous || previous.seats.length !== model.seats.length
      || previous.shownSeat !== model.shownSeat || previous.nobles.length !== model.nobles.length;
    const shape = this.shapeOf(model);
    // A zone that grew (a longer column) widens the view: glide there, pieces stay put.
    const regrown = !reshaped && shape.columns.some((count, seat) => count !== this.shape?.columns[seat]);
    if (reshaped || regrown) this.relayout(model, regrown && !this.reducedQuery.matches);
    // One step or a few (an agent's move and cleanup can arrive together) travel; jumps cut.
    const animate = previous !== null && !reshaped && !this.reducedQuery.matches && Math.abs(model.position - previous.position) <= 3;
    this.apply(model, animate);
    if (previous && previous.winners.length === 0 && model.winners.length > 0) this.effects.play("win", 0.3);
  }

  private apply(model: TableModel, animate: boolean): void {
    this.cues.clear();
    this.targets.clear();
    this.preview(null);
    this.syncDecks(model);
    this.syncCards(model, animate);
    this.syncNobles(model, animate);
    this.syncChips(model, animate);
    this.proxies.sync(model, this.layout!, this.arrangement);
    if (animate) this.playCues();
    this.stage.invalidate();
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    this.tallQuery.removeEventListener("change", this.rearrange);
    this.reducedQuery.removeEventListener("change", this.reduce);
    for (const key of [...this.pieces.keys()]) this.removePiece(key);
    for (const stack of this.stacks.values()) for (const chip of stack) this.discard(chip);
    this.overlay.dispose();
    this.kit.disposeAll();
    this.stage.dispose();
    this.canvas.remove();
    this.host.style.height = "";
  }

  // Layout -----------------------------------------------------------------------------

  private shapeOf(model: TableModel): TableShape {
    const columns = model.seats.map((seat) => Math.max(seat.reserves.length,
      ...BONUS_COLORS.map((color) => seat.purchases.filter((card) => card.bonus === color).length)));
    return { seats: model.seats.length, shownSeat: model.shownSeat, nobles: model.nobles.length, columns };
  }

  private relayout(model: TableModel, glide = false): void {
    this.arrangement = this.tallQuery.matches ? "tall" : "wide";
    this.shape = this.shapeOf(model);
    this.layout = computeLayout(this.shape, this.arrangement);
    this.resize(glide);
  }

  // Reduced motion, asked for mid-motion: the camera and every piece cut to their places.
  private readonly reduce = () => {
    if (!this.reducedQuery.matches) return;
    this.stage.cut();
    this.stage.invalidate();
  };

  // The screen crossed the phone breakpoint: a new frame of reference, so pieces cut to it.
  private readonly rearrange = () => {
    if (!this.model) return;
    this.relayout(this.model);
    this.apply(this.model, false);
  };

  private resize(glide = false): void {
    if (!this.layout) return;
    if (this.arrangement === "tall") {
      const height = `${this.stage.heightFor(this.layout.bounds, this.host.clientWidth)}px`;
      if (this.host.style.height !== height) this.host.style.height = height;
    } else if (this.host.style.height) {
      this.host.style.height = "";
    }
    this.stage.resize(this.host.clientWidth, this.host.clientHeight);
    this.stage.frame(this.layout.bounds, this.arrangement, glide);
  }

  // Pieces ---------------------------------------------------------------------------------

  private makePiece(kind: Kind, root: Group, at: Placement): Piece {
    const piece: Piece = {
      kind, root, rest: copyPlacement(at), shown: copyPlacement(at), flight: null,
      hover: new Spring(0, 22), press: new Spring(0, 30), lift: new Spring(0, 14),
      tiltX: new Spring(0, 16), tiltZ: new Spring(0, 16), glow: new Spring(0, 12), shake: 0,
      halo: null, setCount: null,
    };
    this.stage.scene.add(root);
    this.compose(piece);
    return piece;
  }

  private removePiece(key: string): void {
    const piece = this.pieces.get(key);
    if (!piece) return;
    this.pieces.delete(key);
    this.discard(piece);
  }

  private discard(piece: Piece): void {
    this.moving.delete(piece);
    this.stage.scene.remove(piece.root);
    this.kit.dispose(piece.root);
  }

  // Sends a piece to `rest`: a flight when animating and it moves, else straight there.
  private settle(piece: Piece, rest: Placement, animate: boolean, options: { arc?: number; duration?: number; delay?: number } = {}): boolean {
    if (samePlacement(piece.rest, rest)) return false;
    piece.rest = rest;
    if (animate) {
      const distance = piece.shown.position.distanceTo(rest.position);
      const duration = options.duration ?? Math.min(0.8, 0.38 + distance * 0.04);
      const arc = options.arc ?? Math.min(1.4, 0.2 + distance * 0.09);
      piece.flight = new Flight(copyPlacement(piece.shown), rest, duration, arc, options.delay ?? 0);
    } else {
      piece.flight = null;
      piece.shown = copyPlacement(rest);
    }
    this.wake(piece);
    return true;
  }

  private signal(piece: Piece, kind: "card" | "noble" | "chip", signal: Signal | null): void {
    if (signal && !piece.halo) {
      piece.halo = this.kit.halo(kind);
      piece.root.add(piece.halo);
    }
    if (piece.halo && signal) piece.halo.material.color.copy(this.kit.signal(signal));
    const target = signal ? 1 : 0;
    if (piece.glow.target !== target) {
      piece.glow.target = target;
      this.wake(piece);
    }
  }

  private setLift(piece: Piece, lift: number): void {
    if (piece.lift.target === lift) return;
    piece.lift.target = lift;
    this.wake(piece);
  }

  private wake(piece: Piece): void {
    this.moving.add(piece);
    this.stage.invalidate();
  }

  private syncDecks(model: TableModel): void {
    const layout = this.layout!;
    for (const deck of model.decks) {
      const key = `deck:${deck.tier}`;
      let piece = this.pieces.get(key);
      if (!piece) {
        const made = this.kit.deck(deck.tier);
        piece = this.makePiece("deck", made.root, placement(layout.deck(deck.tier)));
        piece.setCount = made.setCount;
        this.pieces.set(key, piece);
      }
      this.settle(piece, placement(layout.deck(deck.tier)), false);
      piece.setCount?.(deck.count);
      this.signal(piece, "card", deck.selected ? "ok" : null);
      this.setLift(piece, deck.selected ? 0.4 : 0);
      this.targets.set(key, piece);
    }
  }

  private cardPlaces(model: TableModel): Map<string, CardPlace> {
    const layout = this.layout!;
    const places = new Map<string, CardPlace>();
    for (const slot of model.market) {
      if (!slot.card) continue;
      places.set(`card:${slot.card.id}`, {
        card: slot.card, tier: slot.tier, pose: layout.market(slot.slot), seat: null,
        signal: slot.selected ? "ok" : slot.payment ? "accent" : null, lift: slot.selected ? 1 : 0,
      });
    }
    for (const seat of model.seats) {
      const zone = layout.zone(seat.seat);
      BONUS_COLORS.forEach((color, index) => {
        const column = seat.purchases.filter((card) => card.bonus === color);
        column.forEach((card, k) => {
          places.set(`card:${card.id}`, {
            card, tier: card.tier, pose: zone.card(index, k, column.length), seat: seat.seat, signal: null, lift: 0,
          });
        });
      });
      const keys = reserveKeys(seat);
      seat.reserves.forEach((reserve, k) => {
        places.set(keys[k], {
          card: reserve.card, tier: reserve.tier, pose: zone.reserve(k, reserve.blind && reserve.selected), seat: seat.seat,
          faceDown: reserve.blind && !reserve.selected && reserve.card !== null,
          signal: reserve.selected ? "ok" : null, lift: reserve.selected && !reserve.blind ? 1 : 0,
        });
      });
    }
    return places;
  }

  private syncCards(model: TableModel, animate: boolean): void {
    const layout = this.layout!;
    const places = this.cardPlaces(model);
    // Hidden cards that leave a hand this step: a revealed card starts where its back was.
    const vanished = new Map<number, Placement>();
    for (const [key, piece] of this.pieces) {
      if (piece.kind !== "card" || places.has(key)) continue;
      if (key.startsWith("hidden:")) {
        const seat = Number(key.split(":")[1]);
        vanished.set(seat, copyPlacement(piece.shown));
      }
      this.removePiece(key);
    }
    for (const [key, place] of places) {
      const rest = placement(place.pose, place.faceDown);
      let piece = this.pieces.get(key);
      if (!piece) {
        const made = this.kit.card(place.card, place.tier);
        const revealed = place.seat !== null ? vanished.get(place.seat) : undefined;
        // A new card comes off its deck face down, unless it was a known back in a hand.
        const deck = placement({ ...layout.deck(place.tier), y: 0.5 }, place.card !== null);
        const start = animate ? (revealed ?? deck) : rest;
        piece = this.makePiece("card", made, start);
        this.pieces.set(key, piece);
        if (animate) {
          piece.rest = copyPlacement(start);
          this.settle(piece, rest, true, { arc: 1.1, duration: 0.7 });
          this.cues.add(place.card && !place.faceDown ? "flip" : "slide");
        } else {
          piece.rest = rest;
        }
      } else {
        const flipping = piece.rest.quaternion.angleTo(rest.quaternion) > Math.PI / 2;
        if (this.settle(piece, rest, animate, flipping ? { arc: 0.65, duration: 0.42 } : undefined)) {
          this.cues.add(flipping ? "flip" : "slide");
        }
      }
      this.signal(piece, "card", place.signal);
      this.setLift(piece, place.lift);
    }
    model.market.forEach((slot) => {
      if (slot.card) this.targets.set(`market:${slot.slot}`, this.pieces.get(`card:${slot.card.id}`)!);
    });
    for (const seat of model.seats) {
      reserveKeys(seat).forEach((key, k) => this.targets.set(`reserve:${seat.seat}:${k}`, this.pieces.get(key)!));
    }
  }

  private syncNobles(model: TableModel, animate: boolean): void {
    const layout = this.layout!;
    const places = new Map<string, { pose: Pose; signal: Signal | null; lift: number }>();
    for (const slot of model.nobles) {
      if (!slot.noble) continue;
      places.set(`noble:${slot.noble.id}`, {
        pose: layout.noble(slot.slot), signal: slot.picked ? "ok" : slot.pickable ? "accent" : null,
        lift: slot.picked ? 0.7 : slot.pickable ? 0.25 : 0,
      });
    }
    for (const seat of model.seats) {
      seat.nobles.forEach((noble, k) => {
        places.set(`noble:${noble.id}`, { pose: layout.zone(seat.seat).noble(k), signal: null, lift: 0 });
      });
    }
    for (const [key, piece] of this.pieces) {
      if (piece.kind === "noble" && !places.has(key)) this.removePiece(key);
    }
    const catalog = new Map([...model.nobles.flatMap((slot) => (slot.noble ? [slot.noble] : [])),
      ...model.seats.flatMap((seat) => seat.nobles)].map((noble) => [`noble:${noble.id}`, noble]));
    for (const [key, place] of places) {
      const rest = placement(place.pose);
      let piece = this.pieces.get(key);
      if (!piece) {
        piece = this.makePiece("noble", this.kit.noble(catalog.get(key)!), rest);
        this.pieces.set(key, piece);
      } else if (this.settle(piece, rest, animate, { arc: 1.6, duration: 0.9 })) {
        this.cues.add("noble");
      }
      this.signal(piece, "noble", place.signal);
      this.setLift(piece, place.lift);
    }
    model.nobles.forEach((slot) => {
      if (slot.noble) this.targets.set(`noble:${slot.slot}`, this.pieces.get(`noble:${slot.noble.id}`)!);
    });
  }

  // Chips are interchangeable: a stack keeps its own chips, and a move flies the top chips of
  // stacks that shrink to the tops of stacks that grow.
  private syncChips(model: TableModel, animate: boolean): void {
    const layout = this.layout!;
    const wanted = new Map<string, number>();
    model.bank.forEach((stack, color) => wanted.set(`bank:${color}`, stack.held));
    for (const seat of model.seats) seat.tokens.forEach((count, color) => wanted.set(`seat${seat.seat}:${color}`, count));
    for (const key of this.stacks.keys()) if (!wanted.has(key)) wanted.set(key, 0);

    COLORS.forEach((_, color) => {
      const keys = [...wanted.keys()].filter((key) => key.endsWith(`:${color}`));
      const outgoing: Piece[] = [];
      for (const key of keys) {
        const stack = this.stacks.get(key) ?? [];
        this.stacks.set(key, stack);
        while (stack.length > wanted.get(key)!) outgoing.push(stack.pop()!);
      }
      for (const key of keys) {
        const stack = this.stacks.get(key)!;
        while (stack.length < wanted.get(key)!) {
          const chip = outgoing.shift() ?? this.makePiece("chip", this.kit.chip(color), placement(this.stackPose(key, 0)));
          stack.push(chip);
        }
      }
      for (const chip of outgoing) this.discard(chip);
    });

    // Rest places: stacked, except the draft's pending chips, which hover over the shown
    // seat's stack of their color: chips given back lift out of it (danger), chips taken
    // fly over from the bank and wait above it (ok) until the move is confirmed.
    const shown = model.seats[model.shownSeat];
    const shownZone = layout.zone(model.shownSeat);
    let travelled = 0;
    for (const [key, stack] of this.stacks) {
      const [where, colorText] = key.split(":");
      const color = Number(colorText);
      const seat = where === "bank" ? null : model.seats[Number(where.slice(4))];
      const pending = seat ? seat.giving[color] : model.bank[color].taking;
      const settled = stack.length - pending;
      const base = this.stackPose(key, 0);
      const hover = shownZone.chips(color);
      stack.forEach((chip, k) => {
        const lifted = k >= settled;
        let pose: Pose;
        if (lifted) {
          // Taken chips wait above any chips of the same color being given back.
          const level = (seat ? 0 : shown.giving[color]) + k - settled;
          pose = { ...hover, y: hover.y + hoverHeight(shown.tokens[color] - shown.giving[color], level) * hover.scale };
        } else {
          pose = { ...base, y: base.y + k * CHIP_STEP * base.scale };
        }
        const rest = placement(pose);
        if (lifted) rest.quaternion.multiply(new Quaternion().setFromEuler(new Euler(0.35, 0, 0)));
        const far = chip.rest.position.distanceToSquared(rest.position) > 2;
        if (this.settle(chip, rest, animate, far ? { delay: travelled * 0.05, duration: 0.55, arc: 1.0 } : { duration: 0.22, arc: 0.12 })) {
          if (far) travelled += 1;
          // A player's own pick already sounded on touch; chips landing in a stack clack.
          if (far && !lifted) this.cues.add("land");
        }
        this.signal(chip, "chip", lifted ? (seat ? "danger" : "ok") : null);
      });
      // The stack's own signal rings its bottom chip: pickable for a take or a return.
      const pickable = seat ? seat.returning && settled > 0 : model.bank[color].pickable;
      if (settled > 0) this.signal(stack[0], "chip", pickable ? "accent" : null);
      const top = stack[settled - 1];
      if (top) this.targets.set(seat ? `chips:${seat.seat}:${color}` : `bank:${color}`, top);
      // The highest pending chip answers the touch that undoes one: a taken chip put back, a
      // returned one kept.
      if (pending > 0) this.targets.set(seat ? `giving:${color}` : `taking:${color}`, stack[stack.length - 1]);
    }
  }

  private stackPose(key: string, height: number): Pose {
    const layout = this.layout!;
    const [where, colorText] = key.split(":");
    const color = Number(colorText);
    const pose = where === "bank" ? layout.bank(color) : layout.zone(Number(where.slice(4))).chips(color);
    return { ...pose, y: pose.y + height };
  }

  private playCues(): void {
    let delay = 0;
    for (const cue of this.cues) {
      // A landing sounds when chips arrive, not when they leave.
      this.effects.play(cue, cue === "land" ? 0.5 : delay);
      delay += 0.04;
    }
  }

  // Animation --------------------------------------------------------------------------------

  private step(dt: number): boolean {
    // With reduced motion, every change lands in the frame that shows it.
    if (this.reducedQuery.matches) {
      for (const piece of this.moving) {
        piece.flight = null;
        piece.shown = copyPlacement(piece.rest);
        piece.shake = 0;
        for (const spring of [piece.hover, piece.press, piece.lift, piece.tiltX, piece.tiltZ, piece.glow]) spring.snap(spring.target);
        this.compose(piece);
      }
      this.moving.clear();
      return false;
    }
    for (const piece of this.moving) {
      let active = false;
      if (piece.flight) {
        piece.flight.step(dt, piece.shown);
        if (piece.flight.done) {
          piece.flight = null;
          piece.shown = copyPlacement(piece.rest);
        } else {
          active = true;
        }
      }
      for (const spring of [piece.hover, piece.press, piece.lift, piece.tiltX, piece.tiltZ, piece.glow]) {
        active = spring.step(dt) || active;
      }
      if (piece.shake > 0) {
        piece.shake = Math.max(0, piece.shake - dt);
        active = true;
      }
      this.compose(piece);
      if (!active) this.moving.delete(piece);
    }
    return this.moving.size > 0;
  }

  // The drawn transform: the resting or travelling placement plus touch response.
  private compose(piece: Piece): void {
    const { root, shown } = piece;
    const flat = piece.kind !== "chip";
    const lift = piece.lift.value * (flat ? 0.32 : 0.22) + piece.hover.value * (flat ? 0.1 : 0.14) - piece.press.value * 0.05;
    root.position.copy(shown.position);
    root.position.y += lift * shown.scale;
    if (piece.shake > 0) root.position.x += Math.sin(piece.shake * 60) * 0.06 * (piece.shake / 0.35);
    root.quaternion.copy(shown.quaternion);
    // A lifted card leans toward the viewer; a touched one dips toward the finger.
    lean.set((flat ? piece.lift.value * 0.42 : 0) + piece.tiltX.value, 0, piece.tiltZ.value);
    root.quaternion.multiply(leanQuaternion.setFromEuler(lean));
    root.scale.setScalar(shown.scale * (1 + piece.hover.value * 0.03 - piece.press.value * 0.04));
    if (piece.halo) {
      piece.halo.visible = piece.glow.value > 0.01;
      piece.halo.material.opacity = piece.glow.value * HALO_OPACITY;
    }
  }

  // Touch -------------------------------------------------------------------------------------

  private listen(): void {
    const root = this.overlay.root;
    root.addEventListener("pointerover", (event) => {
      const key = this.overlay.keyOf(event.target);
      this.preview(key ? this.proxies.payments.get(key) ?? null : null);
      this.touch(event, (piece) => { piece.hover.target = 1; });
    });
    root.addEventListener("pointerout", (event) => this.touch(event, (piece) => {
      this.preview(null);
      piece.hover.target = 0;
      piece.press.target = 0;
      piece.tiltX.target = 0;
      piece.tiltZ.target = 0;
    }));
    root.addEventListener("focusin", (event) => {
      const key = this.overlay.keyOf(event.target);
      this.preview(key ? this.proxies.payments.get(key) ?? null : null);
      this.touch(event, (piece) => { piece.hover.target = 1; });
    });
    // The card menu's payment under the pointer or focus, or null once it leaves.
    root.addEventListener("board-preview", (event) => this.preview((event as CustomEvent<number[] | null>).detail));
    root.addEventListener("focusout", (event) => this.touch(event, (piece) => {
      this.preview(null);
      piece.hover.target = 0;
    }));
    root.addEventListener("pointerdown", (event) => {
      this.effects.unlock();
      this.touch(event, (piece) => { piece.press.target = 1; });
    });
    root.addEventListener("pointerup", (event) => this.touch(event, (piece) => { piece.press.target = 0; }));
    root.addEventListener("pointercancel", (event) => this.touch(event, (piece) => { piece.press.target = 0; }));
    // A flat piece dips toward the pointer, like a card pressed at that point.
    root.addEventListener("pointermove", (event) => {
      if (event.pointerType === "touch" || this.reducedQuery.matches) return;
      const key = this.overlay.keyOf(event.target);
      const piece = key ? this.targets.get(key) : undefined;
      if (!key || !piece || piece.kind === "chip") return;
      const box = this.overlay.node(key)!.getBoundingClientRect();
      piece.tiltX.target = ((event.clientY - box.top) / box.height - 0.5) * 0.12;
      piece.tiltZ.target = -((event.clientX - box.left) / box.width - 0.5) * 0.12;
      this.wake(piece);
    });
    root.addEventListener("board-reject", (event) => {
      this.rejected = true;
      const key = this.overlay.keyOf(event.target);
      const piece = key ? this.targets.get(key) : undefined;
      if (piece) {
        piece.shake = 0.35;
        this.wake(piece);
      }
      this.effects.play("reject");
      this.effects.buzz(25);
    });
    // A drag on the bare felt turns the view a little (mouse and pen; touch scrolls the page).
    this.canvas.addEventListener("pointerdown", (event) => {
      this.effects.unlock();
      if (event.pointerType === "touch" || event.button !== 0) return;
      this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      this.canvas.setPointerCapture(event.pointerId);
    });
    this.canvas.addEventListener("pointermove", (event) => {
      if (!this.drag || event.pointerId !== this.drag.id) return;
      this.stage.orbit((event.clientX - this.drag.x) * -0.004, (event.clientY - this.drag.y) * 0.003);
    });
    const release = (event: PointerEvent) => {
      if (!this.drag || event.pointerId !== this.drag.id) return;
      this.drag = null;
      this.stage.orbit(0, 0);
    };
    this.canvas.addEventListener("pointerup", release);
    this.canvas.addEventListener("pointercancel", release);
  }

  private touch(event: Event, change: (piece: Piece) => void): void {
    const key = this.overlay.keyOf(event.target);
    const piece = key ? this.targets.get(key) : undefined;
    if (!piece) return;
    change(piece);
    this.wake(piece);
  }

  // Touching a card the player can buy, or one of its menu's payments, lifts the chips that
  // payment costs from their stacks, so the price is felt before it is paid; null puts them back.
  private preview(payment: number[] | null): void {
    for (const chip of this.previewing) {
      chip.lift.target = 0;
      this.signal(chip, "chip", null);
      this.wake(chip);
    }
    this.previewing = [];
    const model = this.model;
    if (!payment || !model) return;
    payment.forEach((count, color) => {
      const stack = this.stacks.get(`seat${model.shownSeat}:${color}`) ?? [];
      for (const chip of stack.slice(Math.max(0, stack.length - count))) {
        chip.lift.target = 1;
        this.signal(chip, "chip", "caution");
        this.previewing.push(chip);
      }
    });
  }

  // A proxy's click: the board's callback, with a pick sound unless the board refused.
  private act(key: string, node: HTMLElement): void {
    const act = this.proxies.acts.get(key);
    if (!act) return;
    this.effects.unlock();
    this.rejected = false;
    act(node);
    if (!this.rejected) {
      this.effects.play("pick");
      this.effects.buzz(8);
    }
  }
}
