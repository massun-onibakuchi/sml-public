import assert from "node:assert/strict";
import { test } from "node:test";

import { createRepoHooks } from "../agent-hooks.ts";

const report = "docs/reports/2026-01-01-study.md";
const note = "docs/findings/training-warm-start.md";
const failure = `Report frontmatter lint failed:\n${report}: missing frontmatter`;
const related = "Existing findings related to 2026-01-01-study.md that it does not list yet:\n- docs/findings/training-warm-start.md";

function fixture() {
  let lint = { code: 1, stdout: failure };
  let catalog = { code: 0, stdout: "" };
  const linted: string[][] = [];
  const cataloged: string[][] = [];
  const hooks = createRepoHooks(async (command, args) => {
    if (command === "git") return { code: 0, stdout: "/repo\n", stderr: "" };
    if (args.some(arg => arg.endsWith("report_frontmatter_lint.py"))) {
      linted.push(args.slice(1));
      return { ...lint, stderr: "" };
    }
    if (args.some(arg => arg.endsWith("finding_catalog.py"))) {
      cataloged.push(args.slice(1));
      return { ...catalog, stderr: "" };
    }
    return { code: 0, stdout: "", stderr: "" };
  });
  return {
    edit: (tool: string, input: unknown) => hooks.afterEdit("/repo", tool, input),
    setLint: (next: { code: number; stdout: string }) => (lint = next),
    setCatalog: (next: { code: number; stdout: string }) => (catalog = next),
    linted,
    cataloged,
  };
}

test("report edits surface frontmatter failures once until they change", async () => {
  const { edit, setLint, linted } = fixture();
  assert.ok((await edit("write", { path: report, content: "# Study\n" }))?.includes(failure));
  assert.equal(await edit("edit", { input: `[${report}#ABCD]\nPUT 1.=1:\n+# Study` }), undefined);
  setLint({ code: 0, stdout: "" });
  assert.equal(await edit("edit", { path: `/repo/${report}` }), undefined);
  setLint({ code: 1, stdout: failure });
  assert.ok((await edit("edit", { path: report }))?.includes(failure));
  assert.deepEqual(linted.at(-1), ["--path", `/repo/${report}`]);
});

test("report edits put unlisted related findings in front of the agent once per change", async () => {
  const { edit, setLint, setCatalog, cataloged } = fixture();
  setLint({ code: 0, stdout: "" });
  setCatalog({ code: 0, stdout: related });
  assert.equal(await edit("write", { path: report, content: "# Study\n" }), related);
  assert.deepEqual(cataloged.at(-1), ["related", `/repo/${report}`]);
  assert.equal(await edit("edit", { path: report }), undefined);
  setCatalog({ code: 0, stdout: "" });
  assert.equal(await edit("edit", { path: report }), undefined);
  setCatalog({ code: 1, stdout: "Traceback" });
  assert.equal(await edit("edit", { path: report }), undefined);
});

test("finding edits run the finding lint and repeat only changed failures", async () => {
  const { edit, setCatalog, cataloged, linted } = fixture();
  const noteFailure = "Finding lint failed:\n- training-warm-start.md: summary must be <= 200 characters";
  setCatalog({ code: 1, stdout: noteFailure });
  assert.equal(await edit("write", { path: note, content: "---\n" }), noteFailure);
  assert.deepEqual(cataloged.at(-1), ["lint", "--path", `/repo/${note}`]);
  assert.equal(await edit("edit", { input: `[${note}#ABCD]\nPUT 1.=1:\n+---` }), undefined);
  setCatalog({ code: 0, stdout: "" });
  assert.equal(await edit("edit", { path: note }), undefined);
  assert.equal(await edit("write", { path: "docs/findings/AGENTS.md", content: "x" }), undefined);
  assert.equal(cataloged.length, 3);
  assert.equal(linted.length, 0);
});

test("edits that only mention reports or are not edits do not run the lint", async () => {
  const { edit, linted, cataloged } = fixture();
  assert.equal(await edit("write", { path: "docs/research/note.md", content: `See ${report}.` }), undefined);
  assert.equal(await edit("edit", { input: `[splendor_ai/model.py#ABCD]\nPUT 1.=1:\n+# ${report}` }), undefined);
  assert.equal(await edit("write", { path: "docs/reports/AGENTS.md", content: "x" }), undefined);
  assert.equal(await edit("read", { path: report }), undefined);
  assert.equal(await edit("read", { path: note }), undefined);
  assert.equal(linted.length, 0);
  assert.equal(cataloged.length, 0);
});
