// The shared board's table seam (ui/static/table.js) as this view consumes it: the model the
// board renders and the `boardTable` installer. The board owns legality and composition; a
// view only draws the model and calls back.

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

// A callback acting on the board, given the DOM node that stands for the item (the board
// shakes it on refusal and anchors its card menu to it).
export type Act = (node: HTMLElement) => void;

// The draft's confirmation, offered while something is drafted (a take, returns, a noble).
export interface Confirm {
  ready: boolean;
  // The confirm button's words: what it does, or what is still missing.
  label: string;
  // Why it is not ready, or what confirming does.
  hint: string;
  // Whether tokens must still be given back.
  returning: boolean;
  act: () => void;
  // Drops the whole draft.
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
  // What buying it would pay, per gem color with gold; null when it cannot be bought now.
  payment: number[] | null;
  act: Act | null;
}

export interface BankStack {
  color: Color;
  held: number;
  // Shown in the bank: held minus the draft's take.
  count: number;
  taking: number;
  pickable: boolean;
  blocked: boolean;
  act: Act;
  // Puts one taken token of this color back in the bank.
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
  // Keeps one token of a color the draft was giving back.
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

// The shared board's globals this build reads: the seam, the board's toast and its API.
export interface BoardGlobals {
  boardTable: BoardTable;
  toast(message: string, kind?: "error" | "info"): void;
  api(path: string, body?: unknown): Promise<unknown>;
}

export const board = globalThis as unknown as BoardGlobals;
