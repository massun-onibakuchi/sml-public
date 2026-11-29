"use strict";

// Board client for one match between seats of any kind: humans, AI actors, or both. The
// match owner (the localhost server, or the browser build's worker) owns the game: the
// client shows one seat's knowledge, composes that seat's decision from the legal choices
// it receives and submits the exact key. `transport.js` supplies `api` and `exportLog`;
// `table.js` draws the table.

const COLORS = ["white", "blue", "green", "red", "black", "gold"];
const GOLD = 5;
const $ = (id) => document.getElementById(id);

let config = null;
let quickPending = false;
let S = null;              // last match state; clock and thinking refresh every poll
let stateAt = 0;           // performance.now() when S.clock and S.thinking were read
let matchId = null;
let reviewIndex = null;    // null: live position
let draft = emptyDraft();
let undoStack = [];
let draftRevision = null;
// The selected card or deck: anchors its action menu, or just a private peek.
let menuTarget = null;

// A draft composes the moves picked piece by piece: a take (with its returns) or a cleanup.
// A card's moves are complete when chosen, so they are played from its menu, never drafted.
function emptyDraft() {
  return { take: [0, 0, 0, 0, 0, 0], ret: [0, 0, 0, 0, 0, 0], noble: null };
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") node.className = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(name, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const sum = (vector) => vector.reduce((total, value) => total + value, 0);
const same = (a, b) => a.length === b.length && a.every((value, index) => value === b[index]);
const fmtClock = (ms) => {
  const seconds = Math.max(0, Math.ceil(ms / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
};

function toast(message, kind = "error") {
  const node = $("toast");
  node.textContent = message;
  node.className = `toast ${kind === "info" ? "info" : ""}`;
  node.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { node.hidden = true; }, 3200);
}

// Shake a refused node; a table view hears `board-reject` to shake the piece it stands for.
function shake(node) {
  if (!node) return;
  node.classList.remove("shake");
  void node.offsetWidth;
  node.classList.add("shake");
  node.dispatchEvent(new CustomEvent("board-reject", { bubbles: true }));
}

function reject(node, message, kind = "error") {
  toast(message, kind);
  shake(node);
}

async function command(path, body = {}) {
  try {
    await api(path, { ...body, match_id: matchId });
  } catch (error) {
    toast(error.message);
  }
  await poll();
}

// Views of the displayed position ------------------------------------------------

function shownHistoryIndex() {
  return reviewIndex ?? S.history.length - 1;
}

function view() {
  const snapshot = S.history[shownHistoryIndex()];
  return { ...snapshot, live: reviewIndex === null };
}

// The seat whose knowledge the board shows and whose decisions it composes.
function viewSeat() { return S.perspective; }
function isHuman(seat) { return S.seats[seat].kind === "human"; }
function humanCount() { return S.seats.filter((seat) => seat.kind === "human").length; }
function seatName(seat) { return isHuman(seat) && humanCount() === 1 ? "You" : S.seats[seat].name; }
// A seat inside a sentence: "your"/"you" for the only human, otherwise its name.
function seatPossessive(seat) { return seatName(seat) === "You" ? "your" : `${seatName(seat)}'s`; }
function seatObject(seat) { return seatName(seat) === "You" ? "you" : seatName(seat); }
// The seat to show next: the acting human, so players sharing a screen each act from
// their own knowledge; otherwise the seat shown so far.
function wantedSeat() {
  if (!S) return null;
  const actor = S.board.current_player;
  return S.status === "running" && S.result === null && isHuman(actor) ? actor : S.perspective;
}

function interactive() {
  return S && reviewIndex === null && S.status === "running" && S.choices.length > 0;
}

function phase() { return S.board.phase; }

// Why the shown seat cannot act now, or null when it can.
function blocked() {
  if (!S) return "Create a match first.";
  if (reviewIndex !== null) return "Return to the live position to act.";
  if (S.status === "ready") return readyHint();
  if (S.status === "paused") return "The game is paused.";
  if (S.status === "finished") return "The game is over.";
  if (!S.choices.length) return `Wait for ${seatObject(S.board.current_player)} to move.`;
  return null;
}

function refuse(node) {
  const reason = blocked();
  if (reason) reject(node, reason, "info");
  return reason !== null;
}

function mainChoices(family) {
  return S.choices.filter((choice) => choice.phase === "main" && choice.family === family);
}

function heldTokens() { return S.board.players[viewSeat()].tokens; }

// Draft composition ------------------------------------------------------------

function pushUndo() {
  undoStack.push(JSON.parse(JSON.stringify(draft)));
}

function resetDraft() {
  draft = emptyDraft();
  undoStack = [];
  closeMenu();
}

function takeExtendable(take) {
  return S.takes.some((legal) => legal.every((count, color) => count >= take[color]));
}

function takeComplete(take) {
  return S.takes.some((legal) => same(legal, take));
}

function takeExcess(take) {
  return Math.max(0, sum(heldTokens()) + sum(take) - 10);
}

function takeKey() {
  const net = draft.take.map((count, color) => count - draft.ret[color]);
  const match = S.choices.find((choice) => choice.phase === "main"
    && choice.family === "take" && same(choice.delta, net));
  return match ? match.key : null;
}

function cleanupNeed() {
  return S.choices.length ? sum(S.choices[0].returned) : 0;
}

function cleanupNobleSlots() {
  return [...new Set(S.choices.map((choice) => choice.noble_slot).filter((slot) => slot !== null))];
}

// The noble the cleanup claims: the human's pick, or the only one when every choice
// claims it (a claimable noble always visits).
function cleanupNoble() {
  if (draft.noble !== null) return draft.noble;
  const slots = cleanupNobleSlots();
  const optional = S.choices.some((choice) => choice.noble_slot === null);
  return slots.length === 1 && !optional ? slots[0] : null;
}

function cleanupKey() {
  const noble = cleanupNoble();
  const match = S.choices.find((choice) => same(choice.returned, draft.ret) && choice.noble_slot === noble);
  return match ? match.key : null;
}

// Tokens the draft must give back to finish: the cleanup's required return, or what a take
// (complete or not) would hold over the 10-token limit.
function returnNeed() {
  if (phase() === "cleanup") return cleanupNeed();
  return takeExcess(draft.take);
}

// Tokens the player could still give back, per color: held ones plus a pending take.
function returnable() {
  const held = heldTokens();
  const taking = phase() === "cleanup" ? COLORS.map(() => 0) : draft.take;
  return COLORS.map((_, color) => held[color] + taking[color] - draft.ret[color]);
}

function resolveDraft() {
  if (phase() === "cleanup") {
    const need = cleanupNeed();
    if (sum(draft.ret) < need) return { key: null, hint: `You hold more than 10 tokens: choose ${need - sum(draft.ret)} to give back.` };
    if (cleanupNobleSlots().length && cleanupNoble() === null) return { key: null, wait: "Choose a noble", hint: "Choose the noble that visits you." };
    const key = cleanupKey();
    return key ? { key, hint: "Ready: confirm to end your turn." } : { key: null, hint: "That return is not legal.", bad: true };
  }
  if (sum(draft.take) === 0) {
    // At ten held tokens taking nothing is a legal take (the null move): a pass.
    const pass = sum(draft.ret) === 0 ? takeKey() : null;
    return { key: pass, pass: pass !== null, hint: "Click bank tokens to take them, or click a card to buy or reserve it." };
  }
  // A take is its net change: whatever was picked and given back, it is ready when that change
  // is one of the decision's legal takes (one token at 9 is three taken and two given back).
  const key = takeKey();
  if (key) return { key, hint: "Ready: confirm to take these tokens." };
  const excess = takeExcess(draft.take);
  const giving = sum(draft.ret);
  if (giving > excess) {
    return { key: null, bad: true, hint: `That gives back ${giving}, more than the ${excess} over the limit of 10: pick another colour, or keep a token you give back.` };
  }
  if (giving < excess) {
    return { key: null, hint: `That would give you ${sum(heldTokens()) + sum(draft.take)} tokens, over the limit of 10: choose ${excess - giving} to give back${takeComplete(draft.take) ? "" : ", or keep picking"}.` };
  }
  if (!takeComplete(draft.take)) return { key: null, wait: "Keep picking", hint: "Keep picking: take three different colours (fewer only when fewer remain) or two of one colour from a pile of four or more." };
  return { key: null, hint: "That take is not legal.", bad: true };
}

function drafting() {
  return sum(draft.take) + sum(draft.ret) > 0 || draft.noble !== null;
}

// The draft's confirmation: its resolution, the tokens still to give back, and the confirm
// button's words, which say what is missing until the draft is ready.
function confirmation() {
  const resolved = resolveDraft();
  const missing = Math.max(0, returnNeed() - sum(draft.ret));
  const label = missing ? `Give back ${missing}`
    : resolved.pass ? "Take nothing"
      : resolved.bad ? "Not legal"
        : resolved.wait ?? "Confirm";
  return { ...resolved, missing, label };
}

function pickBankToken(color, node) {
  if (refuse(node)) return;
  if (phase() !== "main") return reject(node, "Tokens are taken in the main action, not while cleaning up.");
  if (color === GOLD) return reject(node, "Gold is only gained by reserving a card.");
  const next = draft.take.slice();
  next[color] += 1;
  if (!takeExtendable(next)) return reject(node, `Taking ${COLORS[color]} there is not a legal take.`);
  pushUndo();
  draft.take = next;
  fitReturns();
  render();
}

// Puts one token of the take back in the bank, keeping the returns already chosen: swapping a
// color of a take over the limit needs no new returns.
function putBackToken(color, node) {
  if (refuse(node)) return;
  if (phase() !== "main" || draft.take[color] === 0) return reject(node, `No ${COLORS[color]} token is in your take.`);
  pushUndo();
  draft.take = draft.take.slice();
  draft.take[color] -= 1;
  fitReturns();
  render();
}

// Fits the chosen returns to a changed take: a return stays while its token is still held or
// taken, so a swap keeps them; an emptied take drops them all.
function fitReturns() {
  const held = heldTokens();
  draft.ret = draft.ret.map((count, color) => (sum(draft.take) ? Math.min(count, held[color] + draft.take[color]) : 0));
}

function pickReturnToken(color, node) {
  if (refuse(node)) return;
  const need = returnNeed();
  if (need === 0) return reject(node, "You do not need to return tokens.");
  if (sum(draft.ret) >= need) return reject(node, `You only need to return ${need}.`);
  if (returnable()[color] <= 0) return reject(node, `No ${COLORS[color]} token left to return.`);
  pushUndo();
  draft.ret = draft.ret.slice();
  draft.ret[color] += 1;
  render();
}

// Keeps one token the draft was giving back.
function keepToken(color, node) {
  if (refuse(node)) return;
  if (draft.ret[color] === 0) return reject(node, `No ${COLORS[color]} token is being given back.`);
  pushUndo();
  draft.ret = draft.ret.slice();
  draft.ret[color] -= 1;
  render();
}

function pickNoble(slot, node) {
  if (refuse(node)) return;
  if (phase() !== "cleanup") return reject(node, "Nobles visit at the end of your turn.", "info");
  if (!cleanupNobleSlots().includes(slot)) return reject(node, "That noble cannot visit you now.");
  pushUndo();
  draft.noble = slot;
  render();
}

// The card menu -------------------------------------------------------------------
//
// A card's moves, each complete: buying it with each of its legal payments, or reserving
// it. Clicking a card opens its menu; choosing a move plays it at once. The menu stays until
// a choice, another click on the card, an outside click or Escape.

// The words of a token vector: "2 blue, 1 gold".
const tokenWords = (counts) => counts.map((count, color) => (count ? `${count} ${COLORS[color]}` : "")).filter(Boolean).join(", ");

function openCardMenu(source, slot, node, privatePeek = false) {
  if (menuTarget && menuTarget.source === source && menuTarget.slot === slot) {
    closeMenu();
    render();
    return;
  }
  closeMenu();
  if (!interactive() || phase() !== "main") {
    if (privatePeek) menuTarget = { source, slot, node };
    else if (!refuse(node)) reject(node, "Cards are bought or reserved in the main action.");
    render();
    return;
  }
  const buys = source === "deck" ? [] : source === "market"
    ? mainChoices("buy_visible").filter((choice) => choice.market_slot === slot)
    : mainChoices("buy_reserved").filter((choice) => choice.reserve_slot === slot);
  const reserve = source === "deck"
    ? mainChoices("reserve_blind").find((choice) => choice.tier === slot)
    : source === "market"
      ? mainChoices("reserve_visible").find((choice) => choice.market_slot === slot)
      : null;
  const reserved = S.board.players[viewSeat()].reserves.length;
  const reserveWhy = source === "reserve" ? "Already reserved."
    : reserved >= 3 ? "You already hold three reserved cards."
    : source === "deck" ? "That deck is empty." : "Not a legal reservation.";
  const gold = reserve && reserve.delta[GOLD] > 0;
  // Hovering or focusing a payment shows what it spends: a table view lifts those chips.
  const preview = (payment) => () => node.dispatchEvent(new CustomEvent("board-preview", { bubbles: true, detail: payment }));
  const buyButton = (choice, index) => {
    const paid = tokenWords(choice.payment);
    return el("button", {
      type: "button", class: "move primary", "data-testid": `menu-buy-${index}`,
      "aria-label": paid ? `Buy, paying ${paid}` : "Buy for free",
      onclick: () => play(choice.key),
      onpointerenter: preview(choice.payment), onfocus: preview(choice.payment),
      onpointerleave: preview(null), onblur: preview(null),
    }, el("span", { class: "verb" }, "Buy"),
    el("span", { class: "pay" }, paid ? pips(choice.payment) : el("span", { class: "free" }, "free")));
  };
  const menu = $("card-menu");
  menu.replaceChildren(
    ...(source === "deck" ? [] : buys.length ? buys.map(buyButton) : [
      el("button", { type: "button", class: "move primary", disabled: true, "data-testid": "menu-buy-0" },
        el("span", { class: "verb" }, "Buy")),
      el("div", { class: "why" }, "Not affordable with your tokens and bonuses."),
    ]),
    el("button", {
      type: "button", class: `move ${source === "deck" ? "primary" : ""}`, disabled: !reserve, "data-testid": "menu-reserve",
      onclick: () => play(reserve.key),
    }, el("span", { class: "verb" }, source === "deck" ? "Reserve face down" : "Reserve"),
    gold ? el("span", { class: "pay" }, el("span", { class: "pip c-gold", title: "gains 1 gold" }, "+1")) : null),
    reserve ? "" : el("div", { class: "why" }, reserveWhy),
  );
  menu.hidden = false;
  // Beside the card: to its right, or its left where the right has no room, kept inside the
  // viewport (a narrow screen puts it over the card).
  const box = node.getBoundingClientRect();
  const width = menu.offsetWidth;
  const height = menu.offsetHeight;
  const right = box.right + 6;
  const left = right + width <= window.innerWidth - 4 ? right
    : box.left - 6 - width >= 4 ? box.left - 6 - width
      : Math.max(4, window.innerWidth - width - 4);
  const top = Math.max(4, Math.min(box.top, window.innerHeight - height - 4));
  menu.style.left = `${window.scrollX + left}px`;
  menu.style.top = `${window.scrollY + top}px`;
  menuTarget = { source, slot, node };
  render();
}

function closeMenu() {
  if (menuTarget) menuTarget.node.dispatchEvent(new CustomEvent("board-preview", { bubbles: true, detail: null }));
  $("card-menu").hidden = true;
  menuTarget = null;
}

function undo() {
  if (!undoStack.length) return;
  draft = undoStack.pop();
  closeMenu();
  render();
}

function cancelDraft() {
  resetDraft();
  render();
}

// Plays a complete move; whatever was drafted is dropped.
async function play(key) {
  const revision = S.revision;
  resetDraft();
  await command("/api/play", { key, revision });
}

async function confirmDraft() {
  const { key } = resolveDraft();
  if (key) await play(key);
}

// Rendering ---------------------------------------------------------------------

function pips(cost, colors = COLORS) {
  return cost.map((count, color) => count ? el("span", { class: `pip c-${colors[color]}` }, count) : null);
}

// A move's log text with its colors drawn: "2 blue" becomes a blue coin showing 2 and
// "green card" a green card mark. The text itself is the logged contract; only its display
// changes, and each mark keeps the words as its tooltip and accessible name.
// "tier-2 black card" is a card: a count never follows a hyphen.
const COLOR_WORDS = /(?<![-\d])(\d+) (white|blue|green|red|black|gold)\b|\b(white|blue|green|red|black) card\b/g;
function richText(text) {
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(COLOR_WORDS)) {
    const between = text.slice(last, match.index);
    const [words, count, coin, card] = match;
    // Coins in one list read as a row: drop the comma between two of them.
    parts.push(count && between === ", " && parts.length && parts[parts.length - 1].classList?.contains("coin") ? " " : between);
    parts.push(count
      ? el("span", { class: `pip coin c-${coin}`, title: words, "aria-label": words }, count)
      : el("span", { class: "card-mark-wrap", title: words, "aria-label": words }, el("span", { class: `card-mark c-${card}` }), " card"));
    last = match.index + words.length;
  }
  parts.push(text.slice(last));
  return parts;
}

function renderHeader() {
  const status = $("status");
  const labels = { ready: "Ready", running: "Running", paused: "Paused", finished: "Finished" };
  status.textContent = S ? labels[S.status] : "No match";
  status.className = `pill ${S ? S.status : ""}`;
  $("btn-start").disabled = quickPending || !S || S.status !== "ready";
  const pause = $("btn-pause");
  pause.disabled = !S || !["running", "paused"].includes(S.status);
  pause.textContent = S && S.status === "paused" ? "Resume" : "Pause";
  if (!S) { renderTurn(null, ""); $("seedbar").textContent = ""; return; }
  const board = S.board;
  if (quickPending && S.status === "ready") {
    renderTurn("ai", "Preparing players…");
  } else if (S.result) {
    renderTurn("over", resultText(S.result));
  } else {
    const actor = board.current_player;
    const mine = actor === viewSeat() && isHuman(actor);
    const turn = mine ? (humanCount() === 1 ? "Your turn" : `${seatName(actor)}'s turn`) : null;
    const ply = `turn ${board.game_ply + 1}`;
    if (S.status === "running") {
      renderTurn(mine ? "you" : "ai", turn ?? `${seatName(actor)} ${isHuman(actor) ? "to move" : "is thinking…"}`, ply);
    } else {
      const who = turn ?? `${seatName(actor)} to move`;
      renderTurn(S.status, `${S.status === "ready" ? "Ready: press Start" : "Paused"} · ${who}`, ply);
    }
  }
  const s = S.settings;
  const players = S.seats.map((seat) => seat.kind === "agent"
    ? `${seat.name} (actor ${seat.actor.actor.payload_sha256.slice(0, 12)}${seat.ponder ? ", ponders" : ""})`
    : seat.name);
  $("seedbar").replaceChildren(
    "seed ", el("code", { "data-testid": "seed" }, s.seed),
    " · setup ", el("code", {}, s.setup_seed), " · episode ", el("code", {}, s.episode_seed),
    ` · ${players.join(" vs ")} · search ${searchSummary(S.conditions.search)}`,
    ` · ${timeControlText(s.time_control)}`,
    s.show_analysis ? " · analysis shown" : "",
    ` · pauses ${S.pauses}`,
  );
}

// Whose turn it is, as a banner that stays in view: the player's turn stands out, the
// AI's shows it working, so a glance tells whether the board is waiting for you. An
// unchanged banner is left alone so its spinner keeps turning across polls.
function renderTurn(kind, text, ply = "") {
  const node = $("turn");
  const key = `${kind}\n${text}\n${ply}`;
  if (node.dataset.key === key) return;
  node.dataset.key = key;
  node.hidden = kind === null;
  node.className = `turn-banner ${kind ?? ""}`;
  node.replaceChildren(
    ...(kind === "ai" ? [el("span", { class: "spinner" })] : []),
    el("span", { class: "who" }, text),
    ply ? el("span", { class: "ply" }, ply) : "",
  );
}

function resultText({ winners, reason, final_prestige, timed_out_seat }) {
  const names = winners.map(seatName);
  let outcome = !names.length ? "No winner"
    : names.length > 1 ? `${names.join(" and ")} share the win`
      : names[0] === "You" ? "You win" : `${names[0]} wins`;
  if (reason === "timeout") {
    const loser = seatName(timed_out_seat);
    outcome += `; ${loser === "You" ? "you" : loser} ran out of time`;
  } else if (reason === "max_game_plies") {
    outcome += "; turn limit reached";
  }
  const scores = final_prestige.map((points, seat) => `${seatName(seat)}: ${points}`).join(", ");
  return `Game over — ${outcome} (${scores})`;
}

// How a match keeps time, in the player's words.
function timeControlText(control) {
  return control.kind === "bank"
    ? `tournament clock: ${fmtClock(control.seconds * 1000)} each, nothing added per move`
    : `humans ${control.human_seconds} s, AI ${control.agent_seconds} s per turn, timeout ${control.timeout}`;
}

// The running clock: the mover's time left in this turn, or every player's bank under a
// tournament clock. Only the actor's time runs between polls.
function renderClock() {
  const node = $("clock");
  const bank = S && S.clock.kind === "bank";
  // A per-turn clock shows a turn only once the match has one.
  if (!S || S.result || (!bank && (S.status === "ready" || S.clock.actor === null))) {
    node.textContent = "--:--"; node.className = "clock"; node.title = ""; return;
  }
  const { clock } = S;
  const elapsed = clock.running ? performance.now() - stateAt : 0;
  const left = (seat) => clock.remaining_ms[seat] - (seat === clock.actor ? elapsed : 0);
  if (bank) {
    const mine = left(viewSeat());
    node.replaceChildren(...S.seats.flatMap((seat, index) => [
      ...(index ? [" · "] : []),
      el("span", { class: seat.seat === clock.actor && clock.running ? "running" : "" },
        `${seatName(seat.seat)} ${fmtClock(left(seat.seat))}`),
    ]));
    node.className = `clock bank ${isHuman(viewSeat()) && mine < 60000 ? "low" : ""}`;
    node.title = "Time left in each player's bank; running out loses";
    return;
  }
  const remaining = left(clock.actor);
  const text = remaining >= 0 ? fmtClock(remaining) : `+${fmtClock(-remaining)}`;
  if (clock.actor !== viewSeat() || !isHuman(clock.actor)) {
    node.textContent = text; // The turn banner already names the mover.
    node.className = "clock";
    node.title = `Time left in ${seatName(clock.actor)}'s turn`;
    return;
  }
  node.textContent = text;
  node.className = `clock ${remaining < 0 ? "over" : remaining < 10000 ? "low" : ""}`;
  node.title = "Time left in your turn";
}

function renderReview() {
  const reviewing = reviewIndex !== null;
  const allowed = reviewAllowed();
  const last = S ? S.history.length - 1 : 0;
  const index = reviewing ? reviewIndex : last;
  $("review").className = `review ${reviewing ? "active" : ""}`;
  $("btn-first").disabled = !allowed || index === 0;
  $("btn-back").disabled = !allowed || index === 0;
  $("btn-forward").disabled = !allowed || index >= last;
  $("btn-live").disabled = !reviewing;
  $("review-label").textContent = !S ? "" : reviewing
    ? `Reviewing position ${index} / ${last}`
    : allowed ? `Live position ${last} — step back to review` : "Live (pause to review)";
}

function readyHint() {
  return quickPending ? "You can look over the deal. Play starts automatically." : "Press Start to begin the match.";
}

function renderComposer() {
  const node = $("composer");
  if (!S) { node.replaceChildren(el("span", { class: "hint" }, "Create a match to begin.")); return; }
  if (S.result) {
    node.replaceChildren(el("div", { class: "result", "data-testid": "result" }, $("turn").textContent));
    return;
  }
  if (reviewIndex !== null) {
    node.replaceChildren(el("span", { class: "hint" }, "Reviewing a past position: return to Live to act."));
    return;
  }
  if (!interactive()) {
    const hint = S.status === "ready" ? readyHint()
      : S.status === "paused" ? "Paused: the clock is stopped. Step back through the game or resume."
      : `${seatName(S.board.current_player)} is thinking…`;
    node.replaceChildren(el("span", { class: "hint" }, hint));
    return;
  }
  const resolved = confirmation();
  const parts = [el("strong", {}, phase() === "cleanup" ? "Clean up your turn" : "Your action")];
  const summary = [];
  // Each pip of the draft undoes one of its tokens: a taken one goes back to the bank, one
  // being given back is kept.
  const undoPips = (counts, undoOne, label, testid) => counts.map((count, color) => count ? el("button", {
    type: "button", class: `pip draft-pip c-${COLORS[color]}`, title: `${label} ${COLORS[color]}`,
    "aria-label": `${label} ${COLORS[color]}`, "data-testid": `${testid}-${COLORS[color]}`,
    onclick: (event) => undoOne(color, event.currentTarget),
  }, count) : null);
  if (sum(draft.take)) summary.push(el("span", {}, "Take "), ...undoPips(draft.take, putBackToken, "Put back a taken", "draft-take"));
  if (sum(draft.ret)) summary.push(el("span", {}, " Return "), ...undoPips(draft.ret, keepToken, "Keep a returned", "draft-return"));
  if (draft.noble !== null) summary.push(el("span", {}, ` Noble #${S.board.noble_ids[draft.noble]}`));
  // The token count the move would leave, shown as soon as tokens are picked so the
  // 10-token limit is visible before it bites.
  const held = sum(heldTokens());
  const after = held + (phase() === "cleanup" ? 0 : sum(draft.take)) - sum(draft.ret);
  const counting = phase() === "cleanup" ? cleanupNeed() > 0 : sum(draft.take) > 0;
  const counter = counting
    ? el("span", { class: `token-count ${after > 10 ? "over" : ""}`, "data-testid": "token-count" },
      "Your tokens ", after === held ? `${held}` : `${held} → ${after}`, " / 10")
    : null;
  // Giving tokens back happens here, beside the move, rather than only on the player panel.
  const need = returnNeed();
  const { missing } = resolved;
  const returns = need > 0
    ? el("div", { class: "row return-picker", "data-testid": "return-picker" },
      el("span", { class: "return-head" }, missing ? `Give back ${missing}:` : "Giving back:"),
      ...returnable().map((count, color) => count > 0 || draft.ret[color] > 0
        ? el("button", {
          type: "button", class: `token held c-${COLORS[color]} ${missing && count > 0 ? "pickable" : ""}`,
          title: `Give back a ${COLORS[color]} token`, "aria-label": `Give back a ${COLORS[color]} token`,
          "data-testid": `return-${COLORS[color]}`, disabled: !missing || count === 0,
          onclick: (event) => pickReturnToken(color, event.currentTarget),
        }, count, draft.ret[color] ? el("span", { class: "badge ret" }, `-${draft.ret[color]}`) : null)
        : null))
    : null;
  node.replaceChildren(
    ...parts,
    el("div", { class: "row", "data-testid": "draft" }, ...summary, counter ?? ""),
    returns ?? "",
    // The picker and the Confirm label say what to do; the hint would only repeat them,
    // except to flag an illegal return.
    returns && !resolved.bad ? "" : el("div", { class: `hint ${resolved.bad ? "bad" : resolved.key ? "good" : ""}`, "data-testid": "hint" }, resolved.hint),
    el("div", { class: "row" },
      el("button", { class: "primary", disabled: !resolved.key, onclick: confirmDraft, "data-testid": "btn-confirm" }, resolved.label),
      el("button", { disabled: !undoStack.length, onclick: undo, "data-testid": "btn-undo" }, "Undo"),
      el("button", { onclick: cancelDraft, "data-testid": "btn-cancel" }, "Cancel")),
  );
}

// The model's search: the monitor's PUCT settings, budgeted by its clock instead of a
// simulation count, keeping its tree from decision to decision. A developer detail, shown
// in the seed bar and the dialog's Advanced section, never in the AI panel.
function searchSummary(search) {
  return `${search.contract}, c_puct ${search.c_puct}, tree reused`;
}

function renderAi() {
  const node = $("ai");
  if (!S) { node.replaceChildren(el("h2", {}, "AI")); return; }
  const s = S.settings;
  const { thinking } = S;
  const agent = thinking.seat === null ? null : S.seats[thinking.seat].name;
  const spinning = (...text) => el("div", { class: "thinking", "data-testid": "ai-status" }, el("span", { class: "spinner" }), ...text);
  let status;
  if (thinking.active) {
    const sincePoll = S.clock.running ? performance.now() - stateAt : 0;
    const elapsed = (thinking.elapsed_ms + sincePoll) / 1000;
    status = S.clock.kind === "turn" && sincePoll >= S.clock.remaining_ms[thinking.seat]
      ? spinning("Turn time reached — waiting for the move…")
      : spinning(`${agent} is thinking… `, num(elapsed.toFixed(1), 5), " s");
  } else if (thinking.kind === "ponder") {
    status = spinning(`${agent} is thinking during ${seatPossessive(S.board.current_player)} turn…`);
  } else if (thinking.kind === "review") {
    status = spinning(`Game over — ${agent} is analyzing position ${shownHistoryIndex()}…`);
  } else {
    status = el("div", { "data-testid": "ai-status", class: "muted" }, S.result ? "Game over."
      : S.status === "paused" ? "Paused — the search is stopped." : `Idle — waiting for ${seatObject(S.board.current_player)}.`);
  }
  const parts = [el("h2", {}, "AI"), status];
  if (S.error) parts.push(el("div", { class: "error" }, S.error));
  const live = liveAnalysis();
  const review = reviewAnalysis();
  const last = S.last_search;
  const shown = review || live || last;
  if (analysisWithheld(shown)) {
    parts.push(el("div", { class: "muted", "data-testid": "analysis-withheld" },
      "This analysis uses a face-down card. It is available after the game."));
  } else if (review) {
    parts.push(...liveView(review));
  } else if (live) {
    parts.push(...liveView(live));
  } else if (last) {
    parts.push(el("div", {}, `Last move by ${S.seats[last.seat].name}: ${winLabel()} ${fmtPercent(viewValue(last, last.seat_value))}`
      + ` · ${fmtCount(last.simulations)} sims`));
    parts.push(analysisTable(last, last.selected_key));
  } else if (!s.show_analysis && S.status !== "finished") {
    parts.push(el("div", { class: "muted" }, "The AI's thinking is shown when the game ends."));
  }
  node.className = "panel ai";
  node.replaceChildren(...parts);
}

// Each chosen move is numbered by the position it leads to, the same number review
// shows; forced steps belong to their move's position and carry none. Position 0, the
// setup, closes the list.
function renderLog(reactions) {
  const list = $("log");
  const reviewing = reviewIndex !== null;
  const entries = S ? S.log.filter((step) => !(step.forced && step.phase === "cleanup"
    && !step.choice.returned.some(Boolean) && step.choice.noble === null)) : [];
  const position = (index, text) => el("span", { class: "position" }, text ?? `${index}.`);
  const items = entries.toReversed().map((step) => {
    const meta = [];
    if (step.forced) meta.push("forced");
    if (step.elapsed_ms !== null) meta.push(`${(step.elapsed_ms / 1000).toFixed(1)} s`);
    if (step.overtime) meta.push("over time");
    const current = reviewing && !step.forced && step.history_index === reviewIndex;
    return el("li", {
      class: `${step.overtime ? "over" : ""} ${reviewing && step.history_index > reviewIndex ? "future" : ""} ${current ? "current" : ""}`,
      "data-testid": `log-${step.index}`,
      title: step.action_key,
      onclick: () => jumpTo(step.history_index),
    }, position(step.history_index, step.forced ? "" : null),
    el("span", { class: "who" }, `${seatName(step.actor)}: `), richText(step.text),
    meta.length ? el("span", { class: "meta" }, ` (${meta.join(", ")})`) : null,
    ...reactionNotes(step, reactions));
  });
  if (S) {
    items.push(el("li", {
      class: reviewIndex === 0 ? "current" : "",
      "data-testid": "position-start",
      onclick: () => jumpTo(0),
    }, position(0), el("span", { class: "muted" }, "Start position")));
  }
  list.replaceChildren(...items);
}

function renderDecisionHistory() {
  const points = S ? evaluationPoints() : [];
  renderGraph(points);
  renderLog(moveReactions(points));
}

function render() {
  syncReviewAnalysis();
  renderHeader();
  renderClock();
  renderReview();
  renderAi();
  renderDecisionHistory();
  renderTable(S ? view() : null);
  renderComposer();
}

// Review -----------------------------------------------------------------------

function reviewAllowed() { return S && ["paused", "finished"].includes(S.status); }

function jumpTo(index) {
  if (!reviewAllowed()) { toast("Pause the game to review past positions.", "info"); return; }
  const last = S.history.length - 1;
  reviewIndex = index >= last ? null : Math.max(0, index);
  closeMenu();
  render();
}

function step(delta) {
  jumpTo(shownHistoryIndex() + delta);
}

// Server sync ------------------------------------------------------------------

// One state request at a time, so responses apply in order; a poll asked for meanwhile
// runs right after the one in flight, and its callers wait for it.
let polling = null;
let pollQueued = false;

function poll() {
  if (polling) { pollQueued = true; return polling; }
  polling = (async () => {
    try {
      do { pollQueued = false; await pollOnce(); } while (pollQueued);
    } finally {
      polling = null;
    }
  })();
  return polling;
}

async function pollOnce() {
  let value;
  const seat = wantedSeat();
  try {
    // A changed perspective needs the whole state, not only the moving parts.
    const since = S && seat === S.perspective ? S.version : "";
    const query = matchId === null ? "" : `?match=${matchId}&since=${since}${seat === null ? "" : `&seat=${seat}`}`;
    value = await api(`/api/state${query}`);
  } catch (error) {
    return;
  }
  if (value.match_id === null) {
    if (S !== null) { S = null; render(); }
    return;
  }
  if (matchId !== null && value.match_id === matchId && S && value.version < S.version) return;
  if (!value.board && !(S && value.match_id === matchId)) return;
  stateAt = performance.now();
  if (value.board) {
    if (value.match_id !== matchId) {
      reviewIndex = null;
      resetDraft();
      document.body.classList.remove("dealing");
    }
    matchId = value.match_id;
    S = value;
    if (S.revision !== draftRevision) { resetDraft(); draftRevision = S.revision; }
    if (!reviewAllowed()) reviewIndex = null;
    render();
    // The turn passed to another human sharing the board: show that seat next.
    if (wantedSeat() !== S.perspective) pollQueued = true;
  } else {
    // Unchanged since the last full state: only the clock and the agents' thinking moved.
    S = { ...S, clock: value.clock, thinking: value.thinking };
    renderClock();
    renderAi();
    renderDecisionHistory();
  }
}

// Settings ---------------------------------------------------------------------

function randomSeed() {
  const words = crypto.getRandomValues(new Uint32Array(2));
  return ((BigInt(words[0]) << 32n) | BigInt(words[1])).toString();
}

// A seat's choice in the dialog: `human`, or `agent:<actor label>`.
function seatValue(seat) { return seat.kind === "human" ? "human" : `agent:${seat.actor.label}`; }

function openSettings() {
  const selects = [...document.querySelectorAll(".seat-choice")];
  if (!selects[0].options.length) {
    for (const select of selects) {
      select.append(el("option", { value: "human" }, "Human"));
      for (const actor of config.actors) {
        select.append(el("option", { value: `agent:${actor.label}`, title: `actor ${actor.actor.payload_sha256}` },
          actor.label));
      }
    }
    // A human against the last offered actor by default.
    selects[0].value = "human";
    selects[1].value = `agent:${config.actors[config.actors.length - 1].label}`;
  }
  if (S) {
    const s = S.settings;
    S.seats.forEach((seat, index) => { if (selects[index]) selects[index].value = seatValue(seat); });
    const control = s.time_control;
    document.querySelector(`input[name=clock][value=${control.kind}]`).checked = true;
    if (control.kind === "bank") {
      $("set-bank-minutes").value = control.seconds / 60;
    } else {
      $("set-human-seconds").value = control.human_seconds;
      $("set-agent-seconds").value = control.agent_seconds;
      $("set-timeout").value = control.timeout;
    }
    $("set-ponder").checked = S.seats.some((seat) => seat.ponder);
    $("set-analysis").checked = s.show_analysis;
  }
  showClockFields();
  $("set-seed").value = randomSeed();
  loadArchive();
  $("set-search").textContent = `Search: ${searchSummary(config.conditions.search)} · max ${config.max_game_plies} plies`;
  $("set-error").textContent = "";
  $("settings").showModal();
}

// The dialog's seats as match settings; every AI ponders or none does.
function chosenSeats() {
  const ponder = $("set-ponder").checked;
  return [...document.querySelectorAll(".seat-choice")].map((select) => select.value === "human"
    ? { kind: "human" }
    : { kind: "agent", actor: select.value.slice("agent:".length), ponder });
}

// The chosen time control's fields; the other's are hidden and left out of validation.
function showClockFields() {
  const bank = document.querySelector("input[name=clock]:checked").value === "bank";
  for (const [id, shown] of [["set-turn-fields", !bank], ["set-bank-fields", bank]]) {
    $(id).hidden = !shown;
    for (const input of $(id).querySelectorAll("input, select")) input.disabled = !shown;
  }
}

function chosenTimeControl() {
  if (document.querySelector("input[name=clock]:checked").value === "bank") {
    return { kind: "bank", seconds: Math.round(Number($("set-bank-minutes").value) * 60) };
  }
  return {
    kind: "turn",
    human_seconds: Number($("set-human-seconds").value),
    agent_seconds: Number($("set-agent-seconds").value),
    timeout: $("set-timeout").value,
  };
}

// A new match replaces the owner's current one; the board follows it from its first state.
async function newMatch(settings) {
  await api("/api/match", settings);
  matchId = null;
  S = null;
  await poll();
}

async function createMatch(event) {
  event.preventDefault();
  const settings = {
    seats: chosenSeats(),
    time_control: chosenTimeControl(),
    show_analysis: $("set-analysis").checked,
    seed: $("set-seed").value.trim(),
  };
  $("set-create").disabled = true;
  try {
    await newMatch(settings);
    $("settings").close();
  } catch (error) {
    $("set-error").textContent = error.message;
  } finally {
    $("set-create").disabled = false;
  }
}

function quickSettings() {
  const timeout = [...$("set-timeout").options].find((option) => option.defaultSelected) ?? $("set-timeout").options[0];
  const human = { kind: "human" };
  const agent = { kind: "agent", actor: config.actors[config.actors.length - 1].label, ponder: $("set-ponder").defaultChecked };
  return {
    seats: (crypto.getRandomValues(new Uint8Array(1))[0] & 1) === 1 ? [human, agent] : [agent, human],
    time_control: {
      kind: "turn",
      human_seconds: Number($("set-human-seconds").defaultValue),
      agent_seconds: Number($("set-agent-seconds").defaultValue),
      timeout: timeout.value,
    },
    show_analysis: true,
    seed: randomSeed(),
  };
}

async function quickGame(configReady) {
  if (quickPending) return;
  quickPending = true;
  document.body.classList.add("dealing");
  $("btn-quick").disabled = $("btn-custom").disabled = $("btn-settings").disabled = true;
  $("btn-quick").textContent = "Preparing game…";
  $("start-error").textContent = "";
  go("play");
  try {
    await configReady;
    await newMatch(quickSettings());
    // Leaving the table during setup must not start a turn clock off-screen.
    if (currentView() === "play") await command("/api/start");
  } catch (error) {
    $("start-error").textContent = error.message;
    if (currentView() === "play") go("start");
  } finally {
    quickPending = false;
    $("btn-quick").textContent = "Quick Game";
    document.body.classList.remove("dealing");
    $("btn-quick").disabled = $("btn-custom").disabled = $("btn-settings").disabled = !config;
    renderHeader();
    renderComposer();
  }
}

// Views: the start screen (default), the board and the About page, addressed by the URL
// hash so each has a link and the browser's Back returns to the previous one.
const VIEWS = ["start", "play", "about"];

function currentView() {
  const name = location.hash.replace(/^#\/?/, "");
  return VIEWS.includes(name) ? name : "start";
}

function showView() {
  const view = currentView();
  if (document.body.dataset.view === view) return;
  document.body.dataset.view = view;
  if (view !== "play") {
    closeMenu();
    if ($("settings").open) $("settings").close();
  } else if (!S && !quickPending) {
    // An empty board has nothing to show until a match is created.
    openSettings();
  } else {
    render();
  }
  window.scrollTo(0, 0);
  $("view-about").scrollTop = 0;
}

function go(view) {
  const hash = view === "start" ? "#/" : `#/${view}`;
  if (location.hash !== hash) location.hash = hash;
  showView();
}

// Leaving the dialog without a match leaves nothing to show on the board.
function settingsDismissed() {
  if (!S) go("start");
}

async function copyExport(kind) {
  try {
    const { text } = await exportLog(kind, viewSeat());
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // The async export can outlive the click's clipboard permission; copy via selection.
      const area = el("textarea", { style: "position:fixed;opacity:0" }, text);
      document.body.append(area);
      area.select();
      const copied = document.execCommand("copy");
      area.remove();
      if (!copied) throw new Error("the browser refused clipboard access");
    }
    toast(`Copied the ${kind === "json" ? "JSON" : "text"} log.`, "info");
  } catch (error) {
    toast(`Copy failed: ${error.message}`);
  }
}

async function downloadExport(kind) {
  try {
    const { name, text } = await exportLog(kind, viewSeat());
    const url = URL.createObjectURL(new Blob([text], { type: kind === "json" ? "application/json" : "text/plain" }));
    const link = el("a", { href: url, download: name, hidden: true });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  } catch (error) {
    toast(`Download failed: ${error.message}`);
  }
}

async function main() {
  const configReady = api("/api/config").then((value) => { config = value; });
  $("btn-quick").addEventListener("click", () => quickGame(configReady));
  $("btn-quick").disabled = false;
  window.addEventListener("hashchange", () => { if (config || quickPending) showView(); });
  try {
    await configReady;
  } catch (error) {
    $("btn-quick").disabled = true;
    $("start-error").textContent = error.message;
    return;
  }
  $("btn-custom").addEventListener("click", () => { go("play"); if (!$("settings").open) openSettings(); });
  $("btn-custom").disabled = quickPending;
  $("btn-settings").addEventListener("click", openSettings);
  $("btn-start").addEventListener("click", () => command("/api/start"));
  $("btn-pause").addEventListener("click", () => command(S && S.status === "paused" ? "/api/resume" : "/api/pause"));
  $("btn-first").addEventListener("click", () => jumpTo(0));
  $("btn-back").addEventListener("click", () => step(-1));
  $("btn-forward").addEventListener("click", () => step(1));
  $("btn-live").addEventListener("click", () => { reviewIndex = null; render(); });
  $("btn-copy-json").addEventListener("click", () => copyExport("json"));
  $("btn-copy-text").addEventListener("click", () => copyExport("text"));
  $("dl-text").addEventListener("click", () => downloadExport("text"));
  $("dl-json").addEventListener("click", () => downloadExport("json"));
  $("set-random").addEventListener("click", () => { $("set-seed").value = randomSeed(); });
  $("set-swap").addEventListener("click", () => {
    const [first, second] = document.querySelectorAll(".seat-choice");
    [first.value, second.value] = [second.value, first.value];
  });
  for (const radio of document.querySelectorAll("input[name=clock]")) radio.addEventListener("change", showClockFields);
  $("restore-upload").addEventListener("click", restoreFromFile);
  $("settings-form").addEventListener("submit", (event) => {
    if (event.submitter && event.submitter.value === "cancel") { settingsDismissed(); return; }
    createMatch(event);
  });
  $("settings").addEventListener("cancel", settingsDismissed);
  document.addEventListener("keydown", (event) => {
    if ($("settings").open || currentView() !== "play") return;
    if (event.key === "ArrowLeft" && reviewAllowed()) step(-1);
    else if (event.key === "ArrowRight" && reviewAllowed()) step(1);
    else if (event.key === "Escape") { closeMenu(); render(); }
  });
  document.addEventListener("click", (event) => {
    if (menuTarget && !$("card-menu").contains(event.target) && !menuTarget.node.contains(event.target)) {
      closeMenu();
      render();
    }
  });
  await poll();
  showView();
  setInterval(poll, 300);
  setInterval(() => { if (S) { renderClock(); if (S.thinking.active) renderAi(); } }, 100);
}

main();
