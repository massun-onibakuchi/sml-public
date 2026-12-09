import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

import { createRepoHooks } from "../../.agents/hooks/agent-hooks";

export default function repoHooks(pi: ExtensionAPI): void {
  const hooks = createRepoHooks((...args) => pi.exec(...args));
  let stopHookActive = false;

  pi.on("session_start", async (_event, ctx) => {
    await hooks.startSession(ctx.cwd);
  });

  pi.on("input", async (event, ctx) => {
    if (event.source !== "extension") await hooks.startTurn(ctx.cwd, ctx.sessionManager.getSessionId());
  });

  pi.on("tool_call", async (event, ctx) => {
    if (event.toolName !== "bash") return;
    const reason = await hooks.beforeBash(ctx.cwd, event.input);
    if (reason) return { block: true, reason };
  });

  pi.on("tool_result", async (event, ctx) => {
    if (event.isError) return;
    const advice = await hooks.afterEdit(ctx.cwd, event.toolName, event.input);
    if (advice) return { content: [...event.content, { type: "text", text: advice }] };
  });

  pi.on("agent_before_settle", async (event, ctx) => {
    if (event.outcome !== "completed") return;
    const stop = hooks.takeStop(ctx.cwd, ctx.sessionManager.getSessionId(), stopHookActive);
    const results = await Promise.all(hooks.stopChecks.map(check => check(stop)));
    const findings = results.filter(result => result !== undefined);
    if (findings.length === 0) return;
    stopHookActive = true;
    const blocked = findings.some(finding => finding.kind === "block");
    return {
      entries: [...event.entries, {
        type: "custom_message",
        customType: "repo-hooks",
        content: (blocked ? "Resolve the blocking repository hook findings before finishing.\n\n" : "") +
          findings.map(finding => finding.text).join("\n\n"),
        display: false,
      }],
      continue: true,
    };
  });

  pi.on("agent_settled", () => {
    stopHookActive = false;
  });
}
