"use strict";

// The table: nobles, market, decks and bank, and every seat's holdings, as the shown position
// and the decision being composed present them. The board draws it in 2D unless a build
// installs a table view (the browser build's 3D table, `table3d.js`). Every view draws the
// same model and acts only through its `act` callbacks, which run the board's own draft
// composition in app.js; no view decides legality.

function tableModel(snapshot) {
  const board = snapshot.board;
  const { live } = snapshot;
  const acting = live && interactive();
  const main = acting && phase() === "main";
  const nobleSlots = acting && phase() === "cleanup" ? cleanupNobleSlots() : [];
  // The card whose menu is open.
  const marked = (source, slot) => menuTarget !== null && menuTarget.source === source && menuTarget.slot === slot;
  const over = Boolean(board.terminal) || (live && Boolean(S.result));
  const giving = live ? draft.ret : COLORS.map(() => 0);
  // What buying a card would pay, from its first legal purchase (null when unaffordable).
  const payment = (family, field, slot) => {
    const choice = main ? mainChoices(family).find((item) => item[field] === slot) : undefined;
    return choice ? choice.payment : null;
  };
  const confirming = acting && drafting() ? confirmation() : null;
  return {
    // The history index shown: views animate one step and jump across several.
    position: shownHistoryIndex(),
    live,
    acting,
    phase: board.phase,
    shownSeat: viewSeat(),
    current: over ? null : board.current_player,
    winners: live && S.result ? S.result.winners : [],
    // Whether an agent is searching now. Read on demand: thinking changes between full states.
    thinking: () => S !== null && S.thinking.active,
    // The draft's confirmation once something is drafted, for a view to offer beside the
    // pieces: whether it is ready, the confirm button's words, the reason it is not ready, and
    // whether tokens must still go back. Null while nothing is drafted.
    confirm: confirming && {
      ready: confirming.key !== null, label: confirming.label, hint: confirming.hint, returning: confirming.missing > 0,
      act: () => confirmDraft(), cancel: () => cancelDraft(),
    },
    nobles: board.noble_ids.map((id, slot) => ({
      slot, noble: id === null ? null : config.catalog.nobles[id],
      pickable: nobleSlots.includes(slot), picked: draft.noble === slot,
      act: (node) => pickNoble(slot, node),
    })),
    decks: [1, 2, 3].map((tier) => ({
      tier, count: board.deck_counts[tier - 1], selected: marked("deck", tier), enabled: main,
      act: (node) => openCardMenu("deck", tier, node),
    })),
    market: board.market_card_ids.map((id, slot) => ({
      slot, tier: Math.floor(slot / 4) + 1, card: id === null ? null : config.catalog.cards[id],
      selected: marked("market", slot),
      payment: payment("buy_visible", "market_slot", slot),
      act: live && id !== null ? (node) => openCardMenu("market", slot, node) : null,
    })),
    bank: COLORS.map((color, index) => {
      const next = draft.take.slice();
      next[index] += 1;
      const pickable = main && index !== GOLD && takeExtendable(next);
      const take = live ? draft.take[index] : 0;
      return {
        color, held: board.bank_tokens[index], count: board.bank_tokens[index] - take, taking: take,
        pickable, blocked: main && !pickable, act: (node) => pickBankToken(index, node),
        // Puts one of the draft's taken tokens of this color back.
        putBack: (node) => putBackToken(index, node),
      };
    }),
    seats: board.players.map((player, seat) => {
      // The shown human seat's own hand is the one the board composes with.
      const own = seat === viewSeat() && isHuman(seat);
      return {
        seat, name: seatName(seat), human: isHuman(seat), own,
        active: !over && board.current_player === seat, first: board.starting_player === seat,
        prestige: player.prestige, tokens: player.tokens,
        // Tokens the draft gives back from this hand, and whether it is choosing them now.
        giving: own ? giving : COLORS.map(() => 0),
        returning: own && acting && returnNeed() > 0,
        giveBack: own ? (color, node) => pickReturnToken(color, node) : null,
        // Keeps one token of this color the draft was giving back.
        keep: own ? (color, node) => keepToken(color, node) : null,
        bonuses: player.bonuses,
        purchases: snapshot.purchases[seat].map((id) => config.catalog.cards[id]),
        reserves: player.reserves.map((reserve) => {
          // Only the human owner gets a two-sided blind card; all other viewers
          // receive a back with no identifying face, even in the near seat.
          const face = reserve.card_id !== null && (own || !reserve.concealed) ? config.catalog.cards[reserve.card_id] : null;
          const selected = own && marked("reserve", reserve.slot);
          return {
            slot: reserve.slot, tier: reserve.tier, card: face, blind: reserve.concealed, selected,
            payment: own && !reserve.concealed ? payment("buy_reserved", "reserve_slot", reserve.slot) : null,
            act: own && (live || reserve.concealed) ? (node) => openCardMenu("reserve", reserve.slot, node, reserve.concealed)
              : live ? () => toast("That is another player's reserved card.", "info") : null,
          };
        }),
        nobles: snapshot.nobles[seat].map((id) => config.catalog.nobles[id]),
      };
    }),
  };
}

// Table views ------------------------------------------------------------------------

// The installed table view, or null for the 2D table. A view is `{render(model), dispose()}`:
// `render` follows every board render (null: no match) and `dispose` releases it.
let tableView = null;
const TABLE_2D = ["nobles", "market", "bank", "far-seats", "near-seat"];

// The seam a build's table view uses. The board owns an installed view until it is removed,
// by the build or by its own failure, and then draws the 2D table again.
const boardTable = Object.freeze({
  // Where a view mounts: the board column's table slot.
  host: () => $("table-host"),
  install(view) {
    if (tableView) boardTable.remove(tableView);
    tableView = view;
    document.body.classList.add("table-view");
    for (const id of TABLE_2D) $(id).replaceChildren();
    render();
  },
  remove(view) {
    if (tableView !== view) return;
    tableView = null;
    document.body.classList.remove("table-view");
    view.dispose();
    render();
  },
});
globalThis.boardTable = boardTable;

function renderTable(snapshot) {
  const model = snapshot ? tableModel(snapshot) : null;
  if (tableView) {
    try {
      tableView.render(model);
      return;
    } catch (error) {
      console.error(error);
      toast(`The table view failed (${error.message}); showing the 2D board.`);
      boardTable.remove(tableView);
      return;
    }
  }
  if (!model) {
    for (const id of TABLE_2D) $(id).replaceChildren();
    return;
  }
  renderNobles(model);
  renderMarket(model);
  renderBank(model);
  renderPlayers(model);
}

// The 2D table --------------------------------------------------------------------------

// A blind reserve rests face down, including in its owner's hand.
function cardNode(card, { mini = false, onclick = null, selected = false, testid = null, tier = null, peek = false } = {}) {
  if (card === null) {
    if (tier !== null) {
      const label = `Blind reserve · tier ${tier}. ${peek ? "Peek privately" : "Only its owner can peek"}.`;
      return el(peek ? "button" : "div", { type: peek ? "button" : null,
        class: `card hidden ${mini ? "mini" : ""} ${peek ? "actionable" : ""}`,
        title: label, "aria-label": label, "data-testid": testid, onclick },
      el("strong", {}, "Blind"), el("span", { class: "tierlabel" }, `tier ${tier}`));
    }
    return el("div", { class: `card empty ${mini ? "mini" : ""}`, "data-testid": testid });
  }
  return el(peek ? "button" : "div", {
    type: peek ? "button" : null,
    class: `card bonus-${card.bonus} ${mini ? "mini" : ""} ${onclick ? "actionable" : ""} ${selected ? "selected" : ""}`,
    title: `#${card.id} tier ${card.tier} ${card.bonus}, ${card.prestige} pt`,
    "aria-label": peek ? `${card.bonus}, ${card.prestige} points, costs ${tokenWords(card.cost)}. Hide card.` : null,
    "data-testid": testid, "data-card": card.id, onclick,
  },
  el("div", { class: "head" }, el("span", { class: "pts" }, card.prestige || ""), el("span", { class: `gem c-${card.bonus}` })),
  el("div", { class: "cost" }, pips(card.cost)),
  el("span", { class: "tierlabel" }, `#${card.id}`));
}

function nobleNode(noble, { small = false, pickable = false, picked = false, onclick = null, testid = null } = {}) {
  return el("div", {
    class: `noble ${small ? "small" : ""} ${pickable ? "pickable" : ""} ${picked ? "picked" : ""}`,
    title: `Noble #${noble.id}: ${noble.prestige} pt`, onclick, "data-testid": testid, "data-noble": noble.id,
  }, el("span", { class: "pts" }, noble.prestige), el("div", { class: "reqs" }, pips(noble.requirements)));
}

const clickHandler = (act) => (act ? (event) => act(event.currentTarget) : null);

function renderNobles(model) {
  $("nobles").replaceChildren(...model.nobles.map((item) => item.noble === null
    ? el("div", { class: "noble small", style: "opacity:.2" })
    : nobleNode(item.noble, {
      pickable: item.pickable, picked: item.picked, onclick: clickHandler(item.act), testid: `noble-${item.slot}`,
    })));
}

function renderMarket(model) {
  const rows = [3, 2, 1].map((tier) => {
    const deck = model.decks[tier - 1];
    const node = el("button", {
      type: "button", class: `deck ${deck.selected ? "selected" : ""}`, "data-testid": `deck-${tier}`,
      disabled: !deck.enabled,
      "aria-label": `Tier ${tier} deck: ${deck.count} cards`,
      title: "Choose a face-down reservation from this deck.",
      onclick: clickHandler(deck.act),
    },
    el("span", { class: "muted" }, `Tier ${tier}`),
    el("span", { class: "count" }, deck.count));
    const cards = model.market.filter((item) => item.tier === tier).map((item) => cardNode(item.card, {
      testid: `market-${item.slot}`, selected: item.selected, onclick: clickHandler(item.act),
    }));
    return el("div", { class: "tier-row" }, node, ...cards);
  });
  $("market").replaceChildren(...rows);
}

function renderBank(model) {
  const tokens = model.bank.map((item) => el("div", {
    class: `token c-${item.color} ${item.pickable ? "pickable" : item.blocked ? "blocked" : ""}`,
    title: `${item.color}: ${item.held} in the bank`,
    "data-testid": `bank-${item.color}`,
    onclick: clickHandler(item.act),
  }, item.count, item.taking ? el("span", { class: "badge" }, `+${item.taking}`) : null));
  $("bank").replaceChildren(el("span", { class: "label" }, "Bank"), ...tokens);
}

function playerPanel(item) {
  const { seat } = item;
  const tokens = COLORS.map((color, index) => el("div", {
    class: `token held c-${color} ${item.returning ? "pickable" : ""}`,
    title: `${color} tokens`, "data-testid": `p${seat}-token-${color}`,
    onclick: item.giveBack ? (event) => item.giveBack(index, event.currentTarget) : null,
  }, item.tokens[index], item.giving[index] ? el("span", { class: "badge ret" }, `-${item.giving[index]}`) : null));
  const total = sum(item.tokens);
  const bonuses = item.bonuses.map((count, index) => el("span", {
    class: `pip c-${COLORS[index]}`, title: `${COLORS[index]} discount ${count}`, "data-testid": `p${seat}-bonus-${COLORS[index]}`,
  }, count));
  const reserves = item.reserves.map((reserve, index) => cardNode(reserve.blind && !reserve.selected ? null : reserve.card, {
    mini: true, tier: reserve.tier, peek: item.own && reserve.blind, selected: reserve.selected,
    testid: `p${seat}-reserve-${reserve.slot ?? index}`, onclick: clickHandler(reserve.act),
  }));
  return el("div", { class: `player ${item.active ? "active" : ""}`, "data-testid": `player-${seat}` },
    el("div", { class: "seat-summary" },
      el("div", { class: "title" },
        el("span", { class: "name" }, item.name),
        el("span", { class: "prestige", "data-testid": `p${seat}-prestige` }, item.prestige, el("small", {}, " pts")),
        el("div", { class: "seat-badges" },
          item.first ? el("span", { class: "tag" }, "first player") : null,
          el("span", { class: "tag turn" }, "to move"))),
      el("div", { class: "holdings" },
        el("div", { class: "row" }, el("span", { class: "label" }, "Tokens"), ...tokens,
          el("span", { class: `total ${total >= 10 ? "full" : ""}`, "data-testid": `p${seat}-token-total` }, `${total} / 10`)),
        el("div", { class: "row" }, el("span", { class: "label" }, "Bonuses"), ...bonuses,
          el("span", { class: "muted" }, `${item.purchases.length} cards`))),
      item.nobles.length ? el("div", { class: "row" }, el("span", { class: "label" }, `Nobles ${item.nobles.length}`),
        el("div", { class: "cards-row", "data-testid": `p${seat}-nobles` },
          item.nobles.map((noble) => nobleNode(noble, { small: true })))) : null,
    ),
    reserves.length ? el("div", { class: "reserve-hand", role: "group", "aria-label": "Reserved cards" },
      el("span", { class: "label" }, `${reserves.length}/3`),
      el("div", { class: "cards-row", "data-testid": `p${seat}-reserves` }, reserves)) : null,
  );
}

function renderPlayers(model) {
  const near = model.seats.find((seat) => seat.seat === model.shownSeat);
  $("far-seats").replaceChildren(...model.seats.filter((seat) => seat !== near).map(playerPanel));
  $("near-seat").replaceChildren(playerPanel(near));
}
