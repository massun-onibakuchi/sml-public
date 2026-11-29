// Where every piece rests on the table: pure geometry from the table's shape (seats, nobles)
// and the screen's arrangement. Units are card widths; +x right, +z toward the viewer, y up.
// The shown seat sits nearest the viewer; the others share the far edge, in turn order, so
// three- and four-seat tables reuse the same zones at a smaller scale.

import { CHIP_HEIGHT, CHIP_RADIUS } from "../../pieces/pieces.mjs";

export const CARD_WIDTH = 1;
export const CARD_HEIGHT = 1.4;
const GAP = 0.16;
const PITCH_X = CARD_WIDTH + GAP;
const PITCH_Z = CARD_HEIGHT + GAP;
// Chips stack at a hair over their height, so faces never touch.
export const CHIP_STEP = CHIP_HEIGHT + 0.004;
// How a column of cards overlaps: each card shows `step` of its top band above the next,
// tightening to fit `budget` once long. A landscape table cascades every seat's columns;
// a phone cascades its own seat's more tightly and piles the others' (their counts show).
interface Cascade {
  step: number;
  budget: number;
}
const CASCADES: Record<Arrangement, { near: Cascade; far: Cascade }> = {
  wide: { near: { step: 0.3, budget: 1.2 }, far: { step: 0.3, budget: 1.2 } },
  tall: { near: { step: 0.22, budget: 0.66 }, far: { step: 0, budget: 0 } },
};
// Pending chips (a draft's take or return) hover over the shown seat's stack of their color:
// the height, before the zone's scale, of the `level`th one above a stack of `settled`.
const STAGED_GAP = 0.42;
export const hoverHeight = (settled: number, level: number) => settled * CHIP_STEP + STAGED_GAP + level * CHIP_STEP * 1.25;
// Room kept beside a zone for its seat plate (a line of DOM text), in table units.
const PLATE_ROOM = 0.6;
// Cards resting on cards rise by this much each, so their faces never fight.
export const LAYER = 0.018;

// Wide: a landscape board column. Tall: a phone's single column, scrolled.
export type Arrangement = "wide" | "tall";

export interface Pose {
  x: number;
  y: number;
  z: number;
  // Rotation about y, radians.
  yaw: number;
  scale: number;
}

export interface Bounds {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface Zone {
  scale: number;
  // The chip stack of a gem color (0-5): its base.
  chips(color: number): Pose;
  // The `index`th card of a bonus color among `count`, cascading toward the viewer.
  card(color: number, index: number, count: number): Pose;
  // Reserved cards cascade under the gold chips: gold is what reserving earns.
  reserve(index: number, peeking?: boolean): Pose;
  noble(index: number): Pose;
  // The seat plate's anchor on the table: the zone's corner nearest the table's edge, the
  // plate standing above it (far seats) or below it (the shown seat).
  plate: { x: number; z: number; below: boolean };
  bounds: Bounds;
}

export interface Layout {
  bounds: Bounds;
  noble(slot: number): Pose;
  deck(tier: number): Pose;
  market(slot: number): Pose;
  bank(color: number): Pose;
  zone(seat: number): Zone;
}

export interface TableShape {
  seats: number;
  shownSeat: number;
  nobles: number;
  // Per seat, its longest column of cards (a bonus color or its reserves). A wide table
  // grows a zone as its columns do; a tall one keeps room for long columns, so the page
  // never reflows mid-game.
  columns: number[];
}

const pose = (x: number, z: number, scale = 1, y = 0, yaw = 0): Pose => ({ x, y, z, yaw, scale });

// Market card columns: the deck, a wider gap, then four cards.
const DECK_X = -2.4;
const cardX = (column: number) => -1.16 + column * PITCH_X;
// Tier rows: tier 3 farthest, as players lay the market out.
const tierZ = (tier: number) => (2 - tier) * PITCH_Z;

// A seat's holdings in its own frame, before scale: six columns (five bonus colors and
// gold), each a chip stack with its cards below; nobles beside (wide) or below (tall).
const COLUMN_X = (color: number) => (color - 2.5) * PITCH_X;
const CARDS_Z = CHIP_RADIUS + 0.2 + CARD_HEIGHT / 2;
const cascadeStep = (cascade: Cascade, count: number) => (count > 1 ? Math.min(cascade.step, cascade.budget / (count - 1)) : 0);
const cascadeEnd = (cascade: Cascade, count: number) =>
  CARDS_Z + (Math.max(1, count) - 1) * cascadeStep(cascade, count) + CARD_HEIGHT / 2;

function zoneFrame(arrangement: Arrangement, columns: number, cascade: Cascade) {
  if (arrangement === "wide") {
    // Nobles overlap leftward beside the chips; the zone ends below its longest column.
    return {
      noble: (index: number) => ({ x: COLUMN_X(0) - 1.25 - index * 0.34, z: 0.55 }),
      minX: COLUMN_X(0) - 1.25 - 2 * 0.34 - 0.5,
      maxX: COLUMN_X(5) + CARD_WIDTH / 2,
      minZ: -CHIP_RADIUS,
      maxZ: columns === 0 ? 1.1 : cascadeEnd(cascade, columns),
    };
  }
  // Room for the longest column the cascade allows, so the page never reflows mid-game.
  const nobleZ = CARDS_Z + cascade.budget + CARD_HEIGHT / 2 + 0.55;
  return {
    noble: (index: number) => ({ x: COLUMN_X(0) + index * 0.95, z: nobleZ }),
    minX: COLUMN_X(0) - CARD_WIDTH / 2,
    maxX: COLUMN_X(5) + CARD_WIDTH / 2,
    minZ: -CHIP_RADIUS,
    maxZ: nobleZ + 0.45,
  };
}

function makeZone(arrangement: Arrangement, columns: number, scale: number, originX: number, originZ: number, near: boolean): Zone {
  const policy = near ? CASCADES[arrangement].near : CASCADES[arrangement].far;
  const frame = zoneFrame(arrangement, columns, policy);
  const at = (x: number, z: number, y = 0, yaw = 0) => pose(originX + x * scale, originZ + z * scale, scale, y * scale, yaw);
  const cascade = (index: number, count: number) => ({ z: CARDS_Z + index * cascadeStep(policy, count), y: index * LAYER });
  return {
    scale,
    chips: (color) => at(COLUMN_X(color), 0),
    card: (color, index, count) => {
      const { z, y } = cascade(index, count);
      return at(COLUMN_X(color), z, y);
    },
    reserve: (index, peeking = false) => {
      const { z, y } = cascade(index, 3);
      // A slight turn sets reserved cards apart from purchased ones. A privately turned card
      // clears the whole fan; its hit target uses this same pose.
      return at(COLUMN_X(5), z, y + (peeking ? 0.32 : 0), index % 2 === 0 ? 0.06 : -0.06);
    },
    noble: (index) => {
      const { x, z } = frame.noble(index);
      return at(x, z, index * LAYER * 2);
    },
    plate: { x: originX + frame.minX * scale, z: originZ + (near ? frame.maxZ : frame.minZ) * scale, below: near },
    bounds: {
      minX: originX + frame.minX * scale, maxX: originX + frame.maxX * scale,
      minZ: originZ + frame.minZ * scale - (near ? 0 : PLATE_ROOM), maxZ: originZ + frame.maxZ * scale + (near ? PLATE_ROOM : 0),
    },
  };
}

export function computeLayout(shape: TableShape, arrangement: Arrangement): Layout {
  const wide = arrangement === "wide";
  // The center: nobles, decks, market and bank.
  const nobleSpan = 2 * PITCH_Z;
  const noblePitch = wide ? Math.min(PITCH_Z, nobleSpan / Math.max(1, shape.nobles - 1)) : PITCH_X;
  const nobleScale = wide ? Math.min(1, noblePitch - 0.14) : 0.9;
  const marketTop = tierZ(3) - CARD_HEIGHT / 2;
  const marketBottom = tierZ(1) + CARD_HEIGHT / 2;
  const cardsCenter = (cardX(0) + cardX(3)) / 2;
  const noble = (slot: number) => wide
    ? pose(DECK_X - 1.2, (slot - (shape.nobles - 1) / 2) * noblePitch, nobleScale)
    : pose(cardsCenter + (slot - (shape.nobles - 1) / 2) * noblePitch, marketTop - 0.25 - nobleScale / 2, nobleScale);
  const bankPitch = 0.9;
  const bank = (color: number) => wide
    ? pose(cardX(3) + CARD_WIDTH / 2 + 0.3 + CHIP_RADIUS, (color - 2.5) * bankPitch)
    : pose((DECK_X + cardX(3)) / 2 + (color - 2.5) * 0.94, marketBottom + 0.3 + CHIP_RADIUS);
  const center: Bounds = wide
    ? { minX: DECK_X - 1.2 - 0.5, maxX: cardX(3) + CARD_WIDTH / 2 + 0.3 + 2 * CHIP_RADIUS, minZ: marketTop, maxZ: marketBottom }
    : { minX: DECK_X - CARD_WIDTH / 2, maxX: cardX(3) + CARD_WIDTH / 2, minZ: marketTop - 0.25 - nobleScale, maxZ: marketBottom + 0.3 + 2 * CHIP_RADIUS };
  const centerX = (center.minX + center.maxX) / 2;

  // Zones: the shown seat near, the others in turn order across the far edge.
  const frame = zoneFrame(arrangement, 0, CASCADES[arrangement].near);
  const frameWidth = frame.maxX - frame.minX;
  const frameMidX = (frame.minX + frame.maxX) / 2;
  const tableWidth = center.maxX - center.minX;
  const others = Array.from({ length: shape.seats - 1 }, (_, k) => (shape.shownSeat + 1 + k) % shape.seats);
  const nearScale = Math.min(wide ? 0.8 : 0.78, tableWidth / frameWidth);
  const farScale = Math.min(wide ? 0.62 : 0.56, tableWidth / (frameWidth * Math.max(1, others.length)));
  const margin = 0.45;
  const zones = new Map<number, Zone>();
  zones.set(shape.shownSeat, makeZone(arrangement, shape.columns[shape.shownSeat], nearScale,
    centerX - frameMidX * nearScale, center.maxZ + margin - frame.minZ * nearScale, true));
  others.forEach((seat, k) => {
    const slotWidth = tableWidth / others.length;
    const slotX = center.minX + slotWidth * (k + 0.5);
    const far = zoneFrame(arrangement, shape.columns[seat], CASCADES[arrangement].far);
    zones.set(seat, makeZone(arrangement, shape.columns[seat], farScale,
      slotX - frameMidX * farScale, center.minZ - margin - far.maxZ * farScale, false));
  });

  const bounds = [...zones.values()].reduce((box, zone) => ({
    minX: Math.min(box.minX, zone.bounds.minX), maxX: Math.max(box.maxX, zone.bounds.maxX),
    minZ: Math.min(box.minZ, zone.bounds.minZ), maxZ: Math.max(box.maxZ, zone.bounds.maxZ),
  }), center);

  return {
    bounds,
    noble,
    deck: (tier) => pose(DECK_X, tierZ(tier)),
    market: (slot) => pose(cardX(slot % 4), tierZ(Math.floor(slot / 4) + 1)),
    bank,
    zone: (seat) => {
      const zone = zones.get(seat);
      if (!zone) throw new Error(`no zone for seat ${seat}`);
      return zone;
    },
  };
}
