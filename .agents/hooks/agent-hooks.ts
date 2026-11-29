import { randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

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

const GIT_COMMIT = /(?:^|[;&|()\n])\s*(?:rtk\s+(?:proxy\s+)?)?git\s+commit(?:\s|$)/m;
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

export function createRepoHooks(exec: Exec) {
  const fallbackSession = randomUUID();
  const pendingCommits = new Map<string, { root: string; head: string; sessionId: string }>();
  let commands: string[] = [];

  async function gitValue(cwd: string, ...args: string[]): Promise<string> {
    const run = await exec("git", args, { cwd });
    return run.code === 0 ? run.stdout.trim() : "";
  }

  function runHook(root: string, script: string, args: string[] = [], runner = ["python3"]) {
    const [command, ...prefix] = runner;
    return exec(command, [...prefix, join(root, ".agents", "hooks", script), ...args], { cwd: root });
  }

  async function beforeBash(
    cwd: string,
    toolCallId: string,
    input: { command?: unknown; async?: unknown },
    sessionId?: string,
  ): Promise<string | undefined> {
    const command = input.command;
    if (typeof command !== "string") return;
    const guards = COMMAND_GUARDS.filter(([spec]) => command.includes(spec.keyword));
    const checkCommit = input.async !== true && GIT_COMMIT.test(command);
    if (guards.length > 0 || checkCommit) {
      const root = await gitValue(cwd, "rev-parse", "--show-toplevel");
      if (root) {
        for (const [spec, script] of guards) {
          const guard = await runHook(root, script, ["--command", command]);
          if (guard.code !== 0) throw new Error(guard.stderr.trim() || `${spec.provider} command guard failed`);
          const reason = guard.stdout.trim();
          if (reason) return reason;
        }
      }
      if (root && checkCommit) {
        const head = await gitValue(root, "rev-parse", "HEAD");
        if (head) pendingCommits.set(toolCallId, { root, head, sessionId: sessionId || fallbackSession });
      }
    }
    commands.push(command);
  }

  async function afterBash(toolCallId: string, isError: boolean): Promise<string | undefined> {
    const before = pendingCommits.get(toolCallId);
    if (!before) return;
    pendingCommits.delete(toolCallId);
    if (isError) return;
    const review = await runHook(before.root, "spec_review_on_commit.py", ["review", before.head, before.sessionId]);
    if (review.code === 0) return review.stdout.trim() || undefined;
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
      // Keep linter diagnostics intact; only suppress an identical result.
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
    resourceMonitor(COLAB),
    lint("dependency_lint.py"),
    lint("friction_reference_lint.py", [], true),
    gceMonitor,
    identityLint,
    resourceMonitor(KAGGLE),
    resourceMonitor(RUNPOD),
    resourceMonitor(VAST),
    lint("report_frontmatter_lint.py"),
    lint("research_report_link_lint.py", [], true),
    lint("splendor_skill_link_lint.py", [], true, ["uv", "run", "--script"]),
  ];

  function takeStop(cwd: string, sessionId: string, stopHookActive: boolean): StopContext {
    const turnCommands = commands;
    commands = [];
    pendingCommits.clear();
    let repoRoot: Promise<string> | undefined;
    return {
      root: () => repoRoot ??= gitValue(cwd, "rev-parse", "--show-toplevel"),
      sessionId,
      stopHookActive,
      commands: turnCommands,
    };
  }

  return { beforeBash, afterBash, takeStop, stopChecks };
}
