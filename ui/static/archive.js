"use strict";

// Archived games: each AI's record against humans, and restarting any game, archived or
// from a downloaded log. A finished game restores for review; an unfinished one restores
// paused at its last decision.

// A listed game's players, in seat order: humans as "Human" (or their seat names), AIs by
// name.
function playersText(game) {
  return game.seats.map((seat) => seat.name).join(" vs ");
}

function outcomeText(game) {
  const { result } = game;
  if (result === null) return "unfinished";
  const names = result.winners.map((seat) => game.seats[seat].name);
  const outcome = !names.length ? "no winner" : names.length > 1 ? `${names.join(" and ")} share the win` : `${names[0]} wins`;
  const notes = [];
  if (result.reason === "timeout") notes.push("timeout");
  if (game.show_analysis) notes.push("AI thinking shown");
  return notes.length ? `${outcome} (${notes.join(", ")})` : outcome;
}

function clockText(control) {
  return control.kind === "bank"
    ? `tournament ${fmtClock(control.seconds * 1000)}`
    : `${control.human_seconds}s / ${control.agent_seconds}s`;
}

async function loadArchive() {
  const node = $("archive");
  let listing;
  node.replaceChildren(el("div", { class: "muted" }, "Loading archived games…"));
  try {
    listing = await api("/api/archive");
  } catch (error) {
    node.replaceChildren(el("div", { class: "error" }, error.message));
    return;
  }
  const records = listing.records.length
    ? el("table", { "data-testid": "archive-records" },
      el("tr", {}, el("th", {}, "AI"), el("th", {}, "human wins"), el("th", {}, "AI wins"),
        el("th", {}, "draws"), el("th", { title: "games with the AI's thinking shown, and games lost on time" }, "other"), el("th", {}, "unfinished")),
      ...listing.records.map((record) => el("tr", {},
        el("td", { title: record.identity }, record.name),
        el("td", {}, record.human_wins), el("td", {}, record.agent_wins), el("td", {}, record.draws),
        el("td", {}, record.other_finished), el("td", {}, record.unfinished))))
    : null;
  const games = listing.games.map((game) => game.unreadable
    ? el("tr", {}, el("td", { colspan: 5 }, `${game.game_id}: unreadable (${game.unreadable})`))
    : el("tr", { "data-testid": `archive-${game.game_id}` },
      el("td", {}, game.started_at.replace("T", " ").replace("Z", "")),
      el("td", {}, playersText(game)),
      el("td", {}, clockText(game.time_control)),
      el("td", {}, `${outcomeText(game)} · ${game.decisions} moves`),
      el("td", {}, el("button", {
        type: "button", "data-testid": `restore-${game.game_id}`,
        onclick: () => restoreGame({ game_id: game.game_id }),
      }, game.result === null ? "Resume" : "Review"))));
  node.replaceChildren(...[
    records,
    records && el("div", { class: "muted" }, "Games with the AI's thinking shown and games lost on time don't count in the results."),
    games.length ? el("table", { class: "games" }, ...games) : el("div", { class: "muted" }, "No games yet."),
  ].filter(Boolean));
}

async function restoreGame(body) {
  try {
    await api("/api/restore", body);
  } catch (error) {
    $("set-error").textContent = `Restore failed: ${error.message}`;
    return;
  }
  $("settings").close();
  matchId = null;
  S = null;
  await poll();
  // The restore took effect; a failed refresh only delays the board until the next poll.
  toast(!S ? "Restored the game; waiting for the board to refresh."
    : S.status === "finished" ? "Restored the finished game for review."
      : "Restored the game, paused: press Resume to continue.", "info");
}

async function restoreFromFile() {
  const file = $("restore-file").files[0];
  if (!file) { $("set-error").textContent = "Choose a JSON log first."; return; }
  let log;
  try {
    log = JSON.parse(await file.text());
  } catch (error) {
    $("set-error").textContent = `Not a JSON log: ${error.message}`;
    return;
  }
  await restoreGame({ log });
}
