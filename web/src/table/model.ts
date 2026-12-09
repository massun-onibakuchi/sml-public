// The board's table seam (ui/static/table.js). The board owns legality; a view only draws and
// calls back.

export const COLORS = ["white", "blue", "green", "red", "black", "gold"] as const;
export type Color = (typeof COLORS)[number];
export const GOLD = 5;
export const BONUS_COLORS = ["white", "blue", "green", "red", "black"] as const;

export interface Card {
  id: number;
  tier: number;
  bonus: (typeof BONUS_COLORS)[number];
  prestige: number;
  // Per gem color, gold excluded.
  cost: number[];
}

export interface Noble {
  id: number;
  prestige: number;
  requirements: number[];
}

// Given the item's DOM node: the board shakes it on refusal and anchors menus to it.
export type Act = (node: HTMLElement) => void;

export interface Confirm {
  ready: boolean;
  label: string;
  hint: string;
  returning: boolean;
  act: () => void;
  cancel: () => void;
}

export interface NobleSlot {
  slot: number;
  noble: Noble | null;
  pickable: boolean;
  picked: boolean;
  act: Act;
}

export interface Deck {
  tier: number;
  count: number;
  selected: boolean;
  enabled: boolean;
  act: Act;
}

export interface MarketSlot {
  slot: number;
  tier: number;
  card: Card | null;
  selected: boolean;
  // Per gem color with gold; null when unaffordable.
  payment: number[] | null;
  act: Act | null;
}

export interface BankStack {
  color: Color;
  held: number;
  // Held minus the draft's take.
  count: number;
  taking: number;
  pickable: boolean;
  blocked: boolean;
  act: Act;
  putBack: Act;
}

export interface Reserve {
  slot: number | undefined;
  tier: number;
  blind: boolean;
  card: Card | null;
  selected: boolean;
  payment: number[] | null;
  act: Act | null;
}

export interface Seat {
  seat: number;
  name: string;
  human: boolean;
  own: boolean;
  active: boolean;
  first: boolean;
  prestige: number;
  tokens: number[];
  giving: number[];
  returning: boolean;
  giveBack: ((color: number, node: HTMLElement) => void) | null;
  keep: ((color: number, node: HTMLElement) => void) | null;
  bonuses: number[];
  purchases: Card[];
  reserves: Reserve[];
  nobles: Noble[];
}

export interface TableModel {
  position: number;
  live: boolean;
  acting: boolean;
  phase: "main" | "cleanup";
  shownSeat: number;
  current: number | null;
  winners: number[];
  thinking: () => boolean;
  confirm: Confirm | null;
  nobles: NobleSlot[];
  decks: Deck[];
  market: MarketSlot[];
  bank: BankStack[];
  seats: Seat[];
}

export interface TableView {
  render(model: TableModel | null): void;
  dispose(): void;
}

export interface BoardTable {
  host(): HTMLElement;
  install(view: TableView): void;
  remove(view: TableView): void;
}

export interface BoardGlobals {
  boardTable: BoardTable;
  toast(message: string, kind?: "error" | "info"): void;
  api(path: string, body?: unknown): Promise<unknown>;
}

export const board = globalThis as unknown as BoardGlobals;
