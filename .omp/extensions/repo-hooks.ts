import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

import { createRepoHooks, type StopContext } from "../../.agents/hooks/agent-hooks";

export default function repoHooks(omp: ExtensionAPI): void {
  const hooks = createRepoHooks((...args) => omp.exec(...args));

  omp.on("session_start", async (_event, ctx) => {
    await hooks.startSession(ctx.cwd);
  });

  // Only submitted prompts fire input; stop-hook continuations bypass it.
  omp.on("input", async (_event, ctx) => {
    await hooks.startTurn(ctx.cwd, ctx.sessionManager?.getSessionId?.() ?? "");
  });

  omp.on("tool_call", async (event, ctx) => {
    if (event.toolName !== "bash") return;
    const reason = await hooks.beforeBash(ctx.cwd, event.input);
    if (reason) return { block: true, reason };
  });

  omp.on("tool_result", async (event, ctx) => {
    if (event.isError) return;
    const advice = await hooks.afterEdit(ctx.cwd, event.toolName, event.input);
    if (advice) return { additionalContext: advice };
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
  // Separate handlers preserve per-check timing; a combined result keeps blockers from masking
  // monitor advisories.
  omp.on("session_stop", event => {
    const stop = stops.get(event);
    if (!stop?.messages.length) return;
    const text = stop.messages.join("\n\n");
    if (stop.blocked) return { decision: "block", reason: text };
    return { continue: true, additionalContext: text };
  });
}
