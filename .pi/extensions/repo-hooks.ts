import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

import { createRepoHooks } from "../../.agents/hooks/agent-hooks";

export default function repoHooks(pi: ExtensionAPI): void {
  const hooks = createRepoHooks((...args) => pi.exec(...args));
  let stopHookActive = false;

  pi.on("tool_call", async (event, ctx) => {
    if (event.toolName !== "bash") return;
    const reason = await hooks.beforeBash(ctx.cwd, event.toolCallId, event.input, ctx.sessionManager.getSessionId());
    if (reason) return { block: true, reason };
  });

  pi.on("tool_result", async event => {
    const prompt = await hooks.afterBash(event.toolCallId, event.isError);
    if (prompt) pi.sendUserMessage(prompt, { deliverAs: "followUp" });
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
