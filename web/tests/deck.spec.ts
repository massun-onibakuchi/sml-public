import { expect, test } from "@playwright/test";
import { CARD_THICKNESS } from "../pieces/pieces.mjs";
import { deckStackHeight } from "../src/table/deck.ts";

test("empty decks have no stack; short decks still cover the card mesh", () => {
  expect(deckStackHeight(0)).toBe(0);
  expect(deckStackHeight(1)).toBe(CARD_THICKNESS);
  expect(deckStackHeight(2)).toBe(CARD_THICKNESS);
  expect(deckStackHeight(40)).toBeCloseTo(0.26);
});
