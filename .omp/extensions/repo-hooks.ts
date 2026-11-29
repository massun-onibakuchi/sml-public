import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

import { createRepoHooks, type StopContext } from "../../.agents/hooks/agent-hooks";

export default function repoHooks(omp: ExtensionAPI): void {
  const hooks = createRepoHooks((...args) => omp.exec(...args));

  omp.on("tool_call", async (event, ctx) => {
    if (event.toolName !== "bash") return;
    const reason = await hooks.beforeBash(ctx.cwd, event.toolCallId, event.input, ctx.sessionManager?.getSessionId?.());
    if (reason) return { block: true, reason };
  });

  omp.on("tool_result", async event => {
    const prompt = await hooks.afterBash(event.toolCallId, event.isError);
    if (prompt) omp.sendUserMessage(prompt, { deliverAs: "followUp" });
  });

  const stops = new WeakMap<object, { context: StopContext; messages: string[]; blocked: boolean }>();

  omp.on("session_stop", (event, ctx) => {
    const context = hooks.takeStop(
      ctx.cwd,
      ctx.sessionManager?.getSessionId?.() ?? "",
      event.stop_hook_active === true,
    );
    stops.set(event, { context, messages: [], blocked: false });
  });
  for (const check of hooks.stopChecks) {
    omp.on("session_stop", async event => {
      const stop = stops.get(event);
      if (!stop) return;
      const finding = await check(stop.context);
      if (!finding) return;
      stop.messages.push(finding.text);
      stop.blocked ||= finding.kind === "block";
    });
  }
  // Keep checks in separate handlers (OMP times them individually), but return
  // one result so a blocker cannot swallow a resource monitor's advisory.
  omp.on("session_stop", event => {
    const stop = stops.get(event);
    if (!stop?.messages.length) return;
    const text = stop.messages.join("\n\n");
    if (stop.blocked) return { decision: "block", reason: text };
    return { continue: true, additionalContext: text };
  });
}
