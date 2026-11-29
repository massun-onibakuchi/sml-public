"use strict";

// The board's link to the match: here the localhost server's JSON API. The browser-only
// build (web/) replaces this file with one answering the same paths from a Web Worker.

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || response.statusText);
  return value;
}

// The match's replayable log as `seat` may see it, as text: `json` or `text`, with a
// download file name.
async function exportLog(kind, seat) {
  const response = await fetch(`${kind === "json" ? "/api/export.json" : "/api/export.txt"}?seat=${seat}`);
  if (!response.ok) throw new Error((await response.json()).error);
  const disposition = response.headers.get("Content-Disposition") || "";
  const name = (disposition.match(/filename="([^"]+)"/) || [])[1] || `splendor-match.${kind === "json" ? "json" : "txt"}`;
  return { name, text: await response.text() };
}
