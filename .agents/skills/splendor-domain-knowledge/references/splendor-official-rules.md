# Splendor Official Rules Source

Rules for the standard base game with two to four players.

## Components

- 90 development cards: 40 level 1, 30 level 2, 20 level 3.
- 10 noble tiles.
- Tokens: 7 each of white, green, blue, black, and red gems; 5 gold wild tokens.

## Setup

- Support 2, 3, or 4 players.
- Shuffle each development deck separately and reveal 4 face-up cards per level.
- Reveal `num_players + 1` nobles: 3 for 2 players, 4 for 3 players, 5 for 4 players.
- Gold supply is always 5.
- Gem supply depends on player count:
  - 2 players: 4 of each gem color.
  - 3 players: 5 of each gem color.
  - 4 players: 7 of each gem color.

## Turn Actions

Each turn, the current player must perform exactly one action:

- Take 3 gem tokens of different colors.
  - Gold cannot be taken by this action.
  - If fewer than 3 gem colors are available in the supply, the player takes one token of
    each available color: 2 when two colors remain, 1 when one remains. Taking fewer than
    the available colors is not allowed (with two colors left, one token alone is not a
    take).
- Take 2 gem tokens of the same color.
  - This is legal only when at least 4 tokens of that gem color are in the supply before taking.
  - Gold cannot be taken by this action.
- Reserve 1 development card and take 1 gold if gold remains.
  - The reserved card can be face-up from the market or drawn blind from the top of one of the three decks without showing its identity to the other players.
  - If gold remains, taking it is part of the reserve action. If no gold remains, reserve is still legal but takes no gold.
  - A player cannot have more than 3 reserved cards.
  - Reserved cards cannot be discarded; buying them is the only way to remove them from hand.
- Purchase 1 development card.
  - The card can be face-up from the market or one of the current player's reserved cards.
  - Bonuses discount matching gem costs.
  - Gold is wild and can replace any gem, including when the player has matching gem tokens.
  - If bonuses exceed a cost, the player does not take tokens back from the supply.

## End Of Turn

- Each time a face-up market card is reserved or purchased, replace it from the corresponding deck if possible; if the deck is empty, the market keeps fewer than 4 cards in that row.
- A blind reserve does not empty a face-up market slot, so it does not trigger a market refill. The reserving player learns the drawn card's identity, while it remains hidden from the other players.
- During a turn, a player may temporarily hold more than 10 tokens.
- At end of turn, if the player has more than 10 tokens, they must return tokens of their choice until they have exactly 10.
  - Gold counts toward the 10-token limit and may be returned during this cleanup.
  - Therefore, a player who starts a reserve action with 10 tokens still takes gold when it is available, may temporarily hold 11 tokens, then returns one token before the turn ends.
  - The returned tokens may include those just taken. A take followed by its return can
    therefore net fewer new tokens than the take itself: with two colors left and nine
    tokens held, taking both and returning one of them nets one token, although taking
    one alone is not a take.
  - Information revealed earlier in the turn is available when choosing the return: after a face-up reserve, the player has seen the replacement market card; after a blind reserve, the reserving player knows the privately drawn card.
- At the end of the turn, check nobles.
  - A player claims a noble when their permanent bonuses meet the noble requirements.
  - Claiming a noble is not an action.
  - At most one noble can be claimed per turn.
  - If several nobles are claimable, the player chooses one.
  - Because face-up market replacement has already happened, any noble choice is made with the replacement card visible.

## End Of Game

- When a player has at least 15 prestige points at the end of their turn, the end of the game is triggered.
- Continue until all players have had the same number of turns.
- Highest prestige wins.
- If tied, the tied player with the fewest purchased development cards wins.
- If still tied, tied players share the victory.

Under the standard trigger, a player can finish with at most 22 prestige: at most 14
before their final turn, plus a 5-point card and one 3-point noble. A player who already
triggered the ending receives no further turn. Re-derive this bound for variants that
change the trigger, card values, or noble rules.

# Primary sources

- Publisher game page: <https://www.spacecowboys-games.com/game/splendor/>
- Publisher English rules PDF linked from that page: <https://cdn.svc.asmodee.net/production-spacecowboys/uploads/2025/10/SCSPL01EN_SPLENDOR_RULES_LIGHT.pdf>
