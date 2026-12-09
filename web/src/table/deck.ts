import { CARD_THICKNESS } from "../../pieces/pieces.mjs";

const STACK_STEP = 0.0065;

export function deckStackHeight(count: number): number {
  return count === 0 ? 0 : Math.max(CARD_THICKNESS, count * STACK_STEP);
}
