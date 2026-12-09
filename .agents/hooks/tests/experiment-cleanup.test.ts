import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test, type TestContext } from "node:test";
import { promisify } from "node:util";

import { createRepoHooks } from "../agent-hooks.ts";

const run = promisify(execFile);
const archive = "artifacts/experiments/README.md";
const existing = "artifacts/experiments/topic/2026-01-01-existing";
const fresh = "artifacts/experiments/topic/2026-01-02-new";

async function fixture(t: TestContext) {
  const temp = await mkdtemp(join(tmpdir(), "experiment-cleanup-test-"));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const cwd = join(temp, "repo");
  await mkdir(cwd);
  const git = (...args: string[]) => run("git", args, { cwd });
  const write = async (path: string, text = "experiment\n") => {
    const file = join(cwd, path);
    await mkdir(dirname(file), { recursive: true });
    await writeFile(file, text);
  };
  const commit = async () => {
    await git("add", ".");
    await git("-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture");
  };
  await git("init", "-q");
  await write(".gitignore", "*.bin\n");
  await write(archive);
  await write(`${existing}/README.md`);
  await commit();

  const hooks = createRepoHooks(async (command, args, options) => {
    if (command !== "git") return { code: 0, stdout: "", stderr: "" };
    const { stdout, stderr } = await run(command, args, options);
    return { code: 0, stdout, stderr };
  });
  const start = () => hooks.startSession(cwd);
  const stop = async (active = false) => {
    const context = hooks.takeStop(cwd, "fixture", active);
    return (await Promise.all(hooks.stopChecks.map(check => check(context)))).filter(Boolean);
  };
  return { temp, write, commit, start, stop };
}

test("archive edits, additions to old experiments and ignored payloads are silent", async t => {
  const { write, start, stop } = await fixture(t);
  await start();
  await write(archive, "edited archive\n");
  await write(`${existing}/README.md`, "edited experiment\n");
  await write(`${existing}/result.json`);
  await write(`${fresh}/scratch.bin`);
  assert.deepEqual(await stop(), []);
});

test("new experiments already in the worktree diff are advisory and reported once", async t => {
  const { temp, write, start, stop } = await fixture(t);
  const scratch = join(temp, "resume-token");
  await writeFile(scratch, "keep me");
  await write(`${fresh}/README.md`);
  await write(`${fresh}/scripts/run.py`);
  await start();
  assert.deepEqual(await stop(true), []);
  const findings = await stop();
  assert.equal(findings.length, 1);
  assert.equal(findings[0]?.kind, "advice");
  assert.ok(findings[0]?.text.includes(fresh));
  assert.equal(findings[0]?.text.split(fresh).length, 2);
  assert.deepEqual(await stop(), []);
  assert.equal(await readFile(scratch, "utf8"), "keep me");
});

test("experiments committed during a session qualify but are baseline in a new session", async t => {
  const { write, commit, start, stop } = await fixture(t);
  await start();
  await write(`${fresh}/README.md`);
  await commit();
  const findings = await stop();
  assert.equal(findings.length, 1);
  assert.ok(findings[0]?.text.includes(fresh));
  await start();
  assert.deepEqual(await stop(), []);
});
