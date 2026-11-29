"use strict";

// The agents' evaluation on screen: live searches, the win-estimate graph and how much each
// move changed it. Keep each report's value with the seat whose search produced it.

const winPercent = (value) => (value + 1) * 50;

// Two-player reports are zero-sum. Normalize to the board's perspective, not the mover's.
function viewValue(report, value) { return report.seat === viewSeat() ? value : -value; }
function winLabel() { return isHuman(viewSeat()) ? "Your win" : `P${viewSeat() + 1} win`; }

function analysisWithheld(report) {
  return report?.concealed && (!report.top_candidates || (S.status !== "finished" && !isHuman(viewSeat())));
}

function liveAnalysis() {
  return !S || S.status === "finished" ? null : S.thinking.live;
}

function reviewAnalysis() {
  if (!S || S.status !== "finished") return null;
  const { review } = S.thinking;
  return review && review.position === shownHistoryIndex() ? review : null;
}

// Ask for the shown position's analysis whenever a finished game's shown position or
// match changes; the server stops the previous position's search.
let analysisRequest = null;
function syncReviewAnalysis() {
  if (!S || S.status !== "finished") { analysisRequest = null; return; }
  const historyIndex = shownHistoryIndex();
  const request = `${matchId}:${historyIndex}`;
  if (request === analysisRequest) return;
  analysisRequest = request;
  api("/api/analyze", { match_id: matchId, history_index: historyIndex })
    .catch((error) => toast(error.message));
}

// One point per non-forced decision with a visible evaluation, followed by the live
// decision when its evaluation is visible.
function evaluationPoints() {
  const points = [];
  let position = 0;
  for (const step of S.log) {
    if (step.forced) continue;
    const report = step.search ?? step.ponder;
    if (report?.seat_value !== undefined && !analysisWithheld(report)) points.push({ position, step, report });
    position++;
  }
  const live = liveAnalysis();
  if (live?.seat_value !== undefined && !analysisWithheld(live)) points.push({ position, step: null, report: live });
  return points;
}

// Attribute a change to a move only when the same searcher evaluated both adjacent
// decisions. A difference between two agents' opinions isn't a move reaction.
function moveReactions(points) {
  const reactions = new Map();
  for (let i = 0; i + 1 < points.length; i += 1) {
    const here = points[i];
    const next = points[i + 1];
    if (here.step && next.position === here.position + 1 && here.report.seat === next.report.seat) {
      const delta = next.report.seat_value - here.report.seat_value;
      reactions.set(here.step.index, here.step.actor === here.report.seat ? delta : -delta);
    }
  }
  return reactions;
}

// Log annotations for one step: the evaluation change it caused, from the mover's side,
// and for a human move what a pondering agent expected instead.
function reactionNotes(step, reactions) {
  const notes = [];
  const delta = reactions.get(step.index);
  if (delta !== undefined) {
    const forMover = delta * 50;
    const kind = forMover <= -5 ? "bad" : forMover >= 5 ? "good" : "even";
    const shown = Math.abs(forMover).toFixed(1);
    const sign = shown === "0.0" ? "±" : forMover > 0 ? "+" : "−";
    notes.push(el("span", { class: `reaction ${kind}`, "data-testid": `reaction-${step.index}` },
      ` ${sign}${shown}%`));
  }
  if (step.ponder && !analysisWithheld(step.ponder) && step.ponder.top_candidates.length) {
    const expected = step.ponder.top_candidates[0];
    const agent = S.seats[step.ponder.seat].name;
    notes.push(el("span", { class: "meta" }, expected.action_key === step.action_key
      ? ` · as ${agent} expected` : [` · ${agent} expected: `, richText(asOption(expected.text))]));
  }
  return notes;
}

function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

// The graph position of the decision pending at the reviewed snapshot: the number of
// chosen decisions already played there. A chosen step's `history_index` is the
// snapshot its select produced.
function reviewPosition() {
  if (reviewIndex === null) return null;
  return S.log.filter((step) => !step.forced && step.history_index <= reviewIndex).length;
}

function renderGraph(points) {
  const node = $("graph");
  if (!S) { node.replaceChildren(el("h2", {}, "Win estimate")); return; }
  const axisLabel = winLabel();
  const title = `${axisLabel} estimate`;
  if (!points.length) {
    const hidden = !S.settings.show_analysis && S.status !== "finished";
    node.replaceChildren(el("h2", {}, title), el("div", { class: "muted" },
      hidden ? "Shown when the game ends. Turn on “See how the AI thinks” in a new match to watch it live." : "No evaluation yet."));
    return;
  }
  const width = 320;
  const height = 120;
  const reviewed = reviewPosition();
  const span = Math.max(points[points.length - 1].position, reviewed ?? 0, 10);
  const x = (position) => 36 + (position / span) * (width - 44);
  const y = (value) => 9 + (1 - value) / 2 * (height - 18);
  const cursor = reviewed === null ? null : svgEl("line", {
    x1: x(reviewed), x2: x(reviewed), y1: 0, y2: height, class: "cursor", "data-testid": "graph-cursor",
  });
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, class: "graph", "data-testid": "graph",
    role: "img", "aria-label": `${title} by decision` },
    ...[1, 0, -1].map((v) => svgEl("text", { x: 28, y: y(v) + 3, class: "tick" }, fmtPercent(v))),
    svgEl("line", { x1: x(0), x2: width, y1: y(0), y2: y(0), class: "even" }));
  if (cursor) svg.append(cursor);

  const bySeat = S.seats.map(() => []);
  for (const point of points) bySeat[point.report.seat].push(point);
  const legend = el("div", { class: "estimate-legend" });
  const value = ({ report }) => viewValue(report, report.seat_value);
  for (const { seat, name, kind } of S.seats) {
    if (kind !== "agent") continue;
    const samples = bySeat[seat];
    const latest = samples.at(-1);
    const selected = reviewed === null ? undefined : samples.find((p) => p.position === reviewed);
    const label = `By P${seat + 1} · ${name}`;
    if (latest) {
      const series = svgEl("g", { class: `seat-${seat}` },
        svgEl("polyline", { points: samples.map((p) => `${x(p.position)},${y(value(p))}`).join(" "), class: "trend" }));
      const mark = (point) => {
        const state = point === selected ? "reviewed" : reviewed === null && !point.step ? "live" : "";
        const move = point.step ? `${seatName(point.step.actor)}: ${point.step.text}`
          : S.status === "paused" ? "paused search" : "live search";
        const v = value(point);
        series.append(svgEl("circle", {
          cx: x(point.position), cy: y(v), r: state ? 4 : 3, class: state,
        }, svgEl("title", {}, `${label} · ${move} — ${axisLabel} ${fmtPercent(v)}`)));
      };
      mark(latest);
      if (selected && selected !== latest) mark(selected);
      svg.append(series);
    }
    const sample = reviewed === null ? latest : selected;
    legend.append(el("div", { class: `series-key seat-${seat}` },
      el("span", { class: "swatch", "aria-hidden": "true" }), el("span", {}, label),
      el("strong", { "data-testid": "win-estimate", title: sample ? `Decision ${sample.position + 1}` : "Not evaluated" },
        sample ? fmtPercent(value(sample)) : "—")));
  }
  node.replaceChildren(el("div", { class: "graph-heading" }, el("h2", {}, title),
    el("span", { class: "muted" }, reviewed === null ? "Latest visible" : `Position ${reviewIndex}`)), legend, svg);
}

// A move's logged text describes it as done ("took 1 blue"); a move under consideration
// reads as an option ("take 1 blue"). Only the display changes: the logged text is the
// versus-log contract shared with the native match.
const OPTION_VERBS = { took: "take", returned: "return", bought: "buy", reserved: "reserve", claimed: "claim", passed: "pass", ended: "end" };
const asOption = (text) => text.replace(/\b(took|returned|bought|reserved|claimed|passed|ended)\b/g, (verb) => OPTION_VERBS[verb]);

const fmtCount = (value) => value.toLocaleString("en-US");
const fmtPercent = (value) => `${winPercent(value).toFixed(0)}%`;

// Fixed-width, tabular digits keep the live panel from shifting as values change.
const num = (text, width, testid = null) =>
  el("span", { class: "num", style: `min-width: ${width}ch`, "data-testid": testid }, text);

function analysisTable(report, highlight) {
  return el("table", { class: "analysis", "data-testid": "analysis-table" },
    el("colgroup", {}, el("col", { class: "c-visits" }), el("col", { class: "c-share" }), el("col", { class: "c-win" }), el("col", {})),
    el("tr", {}, el("th", { class: "n" }, "visits"), el("th", { class: "n" }, "share"),
      el("th", { class: "n" }, winLabel()), el("th", {}, "choice")),
    ...report.top_candidates.map((candidate) => el("tr", { class: candidate.action_key === highlight ? "selected" : "" },
      el("td", { class: "n" }, fmtCount(candidate.visits)),
      el("td", { class: "n" }, `${(candidate.policy * 100).toFixed(0)}%`),
      el("td", { class: "n" }, candidate.seat_value === null ? "–" : fmtPercent(viewValue(report, candidate.seat_value))),
      el("td", { class: "choice", title: asOption(candidate.text) }, el("div", {}, richText(asOption(candidate.text)))))));
}

// The live search: what an agent is considering, or where it expects another seat to move.
// Its own move needs no heading: the "Thinking…" status above already says so.
function liveView(live) {
  const top = live.top_candidates.length ? live.top_candidates[0].action_key : null;
  return [
    live.kind === "move" ? "" : el("div", { class: "live-head", "data-testid": "live-analysis" },
      `${S.seats[live.seat].name} expects ${seatObject(live.actor)} to play`),
    el("div", { class: "live-stats" },
      `${winLabel()} `, num(fmtPercent(viewValue(live, live.seat_value)), 4),
      " · ", num(fmtCount(live.simulations), 7), " sims"),
    analysisTable(live, top),
  ];
}
