import { randomUUID } from "node:crypto";
import { mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";

type Exec = (
  command: string,
  args: string[],
  options: { cwd: string },
) => Promise<{ code: number; stdout: string; stderr: string }>;

export type StopContext = {
  root: () => Promise<string>;
  sessionId: string;
  stopHookActive: boolean;
  commands: string[];
};

type Finding = { kind: "block" | "advice"; text: string };
type StopCheck = (context: StopContext) => Promise<Finding | undefined>;

const COLAB = { provider: "Colab", keyword: "colab", script: "colab-session-monitor.py" };
const KAGGLE = { provider: "Kaggle", keyword: "kaggle", script: "kaggle-session-monitor.py" };
const RUNPOD = { provider: "Runpod", keyword: "runpodctl", script: "runpod-pod-monitor.py" };
const VAST = { provider: "Vast.ai", keyword: "vastai", script: "vast-instance-monitor.py" };
const COMMAND_GUARDS = [
  [COLAB, "colab-command-guard.py"],
  [RUNPOD, "runpod-command-guard.py"],
] as const;

function advice(text: string): Finding | undefined {
  return text ? { kind: "advice", text } : undefined;
}

const EXPERIMENTS = "artifacts/experiments";
const REPORT = /^docs\/reports\/\d{4}-\d{2}-\d{2}-[^/]+\.md$/;
const FINDING = /^docs\/findings\/(?!AGENTS\.md$)[^/]+\.md$/;

function experimentDirectories(paths: string): Set<string> {
  const directories = new Set<string>();
  for (const path of paths.split("\0")) {
    const [artifacts, experiments, topic, study, file] = path.split("/");
    if (artifacts === "artifacts" && experiments === "experiments" && topic && study && file) {
      directories.add(`${EXPERIMENTS}/${topic}/${study}`);
    }
  }
  return directories;
}

export function createRepoHooks(exec: Exec) {
  const fallbackSession = randomUUID();
  let commands: string[] = [];
  let experimentBaseline: { root: string; existing: Set<string>; reminded: Set<string> } | undefined;

  async function startSession(cwd: string): Promise<void> {
    experimentBaseline = undefined;
    surfaced.clear();
    const root = await gitValue(cwd, "rev-parse", "--show-toplevel");
    if (!root) return;
    // Compare against the committed tree, not uncommitted work, at session start.
    const tree = await exec("git", ["ls-tree", "-rz", "--name-only", "HEAD", "--", EXPERIMENTS], { cwd: root });
    if (tree.code === 0) {
      experimentBaseline = { root, existing: experimentDirectories(tree.stdout), reminded: new Set() };
    }
  }

  async function experimentCleanup({ root: repoRoot, stopHookActive }: StopContext): Promise<Finding | undefined> {
    const baseline = experimentBaseline;
    if (!baseline || stopHookActive || await repoRoot() !== baseline.root) return;
    const files = await exec("git", ["ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", EXPERIMENTS], {
      cwd: baseline.root,
    });
    if (files.code !== 0) return;
    const added = [...experimentDirectories(files.stdout)].filter(path =>
      !baseline.existing.has(path) && !baseline.reminded.has(path));
    if (added.length === 0) return;
    for (const path of added) baseline.reminded.add(path);
    return advice(
      `New experiment artifacts: ${added.sort().map(path => JSON.stringify(path)).join(", ")}.\n\n` +
      "Before finishing, review any scratch files or directories you created for this work, wherever they are. " +
      "Delete only what you’re sure is no longer needed. Keep data needed by running jobs or to resume or reproduce the experiment. " +
      "Verify required results are saved durably before deleting their local copies. If you’re unsure, leave the data in place and finish normally.",
    );
  }

  async function gitValue(cwd: string, ...args: string[]): Promise<string> {
    const run = await exec("git", args, { cwd });
    return run.code === 0 ? run.stdout.trim() : "";
  }

  function runHook(root: string, script: string, args: string[] = [], runner = ["python3"]) {
    const [command, ...prefix] = runner;
    return exec(command, [...prefix, join(root, ".agents", "hooks", script), ...args], { cwd: root });
  }

  async function beforeBash(cwd: string, input: { command?: unknown }): Promise<string | undefined> {
    const command = input.command;
    if (typeof command !== "string") return;
    const guards = COMMAND_GUARDS.filter(([spec]) => command.includes(spec.keyword));
    if (guards.length > 0) {
      const root = await gitValue(cwd, "rev-parse", "--show-toplevel");
      if (root) {
        for (const [spec, script] of guards) {
          const guard = await runHook(root, script, ["--command", command]);
          if (guard.code !== 0) throw new Error(guard.stderr.trim() || `${spec.provider} command guard failed`);
          const reason = guard.stdout.trim();
          if (reason) return reason;
        }
      }
    }
    commands.push(command);
  }

  // Surface report and finding problems when the file is written, not first at Stop after it has
  // been committed, and put existing findings in front of a report while it is designed or closed.
  // Each message repeats only when its text changes.
  const surfaced = new Map<string, string>();
  function fresh(key: string, text: string | undefined): string | undefined {
    const repeat = text === surfaced.get(key);
    if (text) surfaced.set(key, text);
    else surfaced.delete(key);
    return repeat ? undefined : text;
  }

  async function afterEdit(cwd: string, toolName: string, input: unknown): Promise<string | undefined> {
    if ((toolName !== "edit" && toolName !== "write") || typeof input !== "object" || input === null) return;
    const targets: string[] = [];
    if ("path" in input && typeof input.path === "string") targets.push(input.path);
    // OMP hashline edits name their files in `[path#TAG]` headers.
    if ("input" in input && typeof input.input === "string") {
      for (const match of input.input.matchAll(/^\[(.+)#[0-9A-F]{4}\]$/gm)) targets.push(match[1]);
    }
    if (!targets.some(target => /(^|\/)(\d{4}-\d{2}-\d{2}-[^/]+|findings\/[^/]+)\.md$/.test(target))) return;
    const root = await gitValue(cwd, "rev-parse", "--show-toplevel");
    if (!root) return;
    // Git reports the canonical root; a cwd under a symlink (/var -> /private/var) must match it.
    const canonical = await Promise.all(targets.map(target => {
      const path = resolve(cwd, target);
      return realpath(path).catch(() => path);
    }));
    const messages: string[] = [];
    for (const path of new Set(canonical.map(path => relative(root, path)))) {
      const file = join(root, path);
      if (REPORT.test(path)) {
        const lint = await runHook(root, "report_frontmatter_lint.py", ["--path", file]);
        const failure = lint.code === 0 ? undefined : `${lint.stdout.trim() || lint.stderr.trim() || "Report frontmatter lint failed"}\n\n` +
          "Fix the frontmatter before committing; the contract is `python3 .agents/hooks/report_catalog.py contract`.";
        const related = await runHook(root, "finding_catalog.py", ["related", file]);
        messages.push(
          fresh(`lint:${path}`, failure) ?? "",
          fresh(`related:${path}`, related.code === 0 ? related.stdout.trim() || undefined : undefined) ?? "",
        );
      } else if (FINDING.test(path)) {
        const lint = await runHook(root, "finding_catalog.py", ["lint", "--path", file]);
        const failure = lint.code === 0 ? undefined : lint.stdout.trim() || lint.stderr.trim() || "Finding lint failed";
        messages.push(fresh(`lint:${path}`, failure) ?? "");
      }
    }
    const text = messages.filter(Boolean).join("\n\n");
    return text || undefined;
  }

  async function startTurn(cwd: string, sessionId: string): Promise<void> {
    const root = await gitValue(cwd, "rev-parse", "--show-toplevel");
    if (root) await runHook(root, "doc_review.py", ["snapshot", sessionId || fallbackSession]);
  }

  // Once per session, independent of other stop hooks' continuations.
  async function docReview({ root: repoRoot, sessionId }: StopContext): Promise<Finding | undefined> {
    const root = await repoRoot();
    if (!root) return;
    const run = await runHook(root, "doc_review.py", ["review", sessionId || fallbackSession]);
    if (run.code === 0) return advice(run.stdout.trim());
  }

  function lint(script: string, args: string[] = [], recheck = false, runner?: string[]): StopCheck {
    const reported = new Set<string>();
    let scope: string | undefined;
    return async ({ root: repoRoot, sessionId, stopHookActive }) => {
      if (stopHookActive && !recheck) return;
      const root = await repoRoot();
      if (!root) return;
      const run = await runHook(root, script, args, runner);
      if (run.code === 0) return;

      const currentScope = `${root}\0${sessionId}`;
      if (scope !== currentScope) {
        reported.clear();
        scope = currentScope;
      }
      const text = run.stdout.trim() || run.stderr.trim() || `Repository hook failed: ${script}`;
      if (reported.has(text)) return;
      reported.add(text);
      return { kind: "block", text };
    };
  }

  function resourceMonitor(spec: typeof COLAB): StopCheck {
    return async ({ root: repoRoot, sessionId, stopHookActive, commands }) => {
      if (stopHookActive) return;
      const candidates = commands.filter(command => command.includes(spec.keyword));
      if (candidates.length === 0) return;
      const root = await repoRoot();
      const run = root ? await runHook(root, spec.script, ["--prompt", "--session-id", sessionId, ...candidates]) : undefined;
      if (!run || run.code !== 0) {
        return { kind: "block", text: `The ${spec.provider} session monitor adapter failed. Stop nothing and report this failure to the user.` };
      }
      return advice(run.stdout.trim());
    };
  }

  async function gceMonitor({ root: repoRoot, sessionId, stopHookActive, commands }: StopContext): Promise<Finding | undefined> {
    const root = await repoRoot();
    if (!root) return;
    const dir = await mkdtemp(join(tmpdir(), "gce-instance-monitor-"));
    try {
      const payloadPath = join(dir, "payload.json");
      await writeFile(payloadPath, JSON.stringify({ session_id: sessionId, stop_hook_active: stopHookActive, commands }), { mode: 0o600 });
      const run = await runHook(root, "gce-instance-monitor.py", ["--payload-file", payloadPath, "--text"]);
      if (run.code === 0) return advice(run.stdout.trim());
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }

  async function identityLint({ root: repoRoot, sessionId, stopHookActive }: StopContext): Promise<Finding | undefined> {
    if (stopHookActive) return;
    const root = await repoRoot();
    if (!root) return;
    const run = await runHook(root, "identity_gate_lint.py", ["text", ...(sessionId ? ["--session-id", sessionId] : [])]);
    if (run.code === 0) return advice(run.stdout.trim());
  }

  const stopChecks = [
    experimentCleanup,
    docReview,
    resourceMonitor(COLAB),
    lint("dependency_lint.py"),
    lint("friction_reference_lint.py", [], true),
    gceMonitor,
    identityLint,
    resourceMonitor(KAGGLE),
    resourceMonitor(RUNPOD),
    resourceMonitor(VAST),
    lint("report_frontmatter_lint.py"),
    lint("finding_catalog.py", ["lint"]),
    lint("research_report_link_lint.py", [], true),
    lint("splendor_skill_link_lint.py", [], true, ["uv", "run", "--script"]),
  ];

  function takeStop(cwd: string, sessionId: string, stopHookActive: boolean): StopContext {
    const turnCommands = commands;
    commands = [];
    let repoRoot: Promise<string> | undefined;
    return {
      root: () => repoRoot ??= gitValue(cwd, "rev-parse", "--show-toplevel"),
      sessionId,
      stopHookActive,
      commands: turnCommands,
    };
  }

  return { startSession, startTurn, beforeBash, afterEdit, takeStop, stopChecks };
}
