import { readFileSync, writeFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

const clocks = [
  { name: "the per-turn forfeit", ends: true, set: (page: Page) => perTurn(page, "forfeit") },
  { name: "the per-turn flag", ends: false, set: (page: Page) => perTurn(page, "flag") },
  { name: "the tournament bank", ends: true, set: tournament },
];

async function perTurn(page: Page, policy: string): Promise<void> {
  await page.getByTestId("set-human-seconds").fill("2");
  await page.getByTestId("set-timeout").selectOption(policy);
}

async function tournament(page: Page): Promise<void> {
  const by = (id: string) => page.getByTestId(id);
  await expect(by("set-bank-fields")).toBeHidden();
  await by("set-clock-bank").check();
  await expect(by("set-turn-fields")).toBeHidden();
  await by("set-bank-minutes").fill("0.1");
}

for (const clock of clocks) {
  test(`ordinary board polling applies ${clock.name} on time`, async ({ page }, testInfo) => {
    const by = (id: string) => page.getByTestId(id);
    await page.goto("/#/play");
    await expect(by("settings")).toBeVisible();
    await clock.set(page);
    await expect(by("set-seat-0")).toHaveValue("human");
    await by("set-advanced").click();
    await by("set-ponder").uncheck();
    await by("set-seed").fill("7");
    await by("set-create").click();
    await expect(by("settings")).toBeHidden({ timeout: 60_000 });
    await by("btn-start").click();
    await expect(by("status")).toHaveText("Running");

    // Only versioned polling runs: a full state request or command would itself expire the
    // clock.
    if (clock.ends) {
      await expect(by("status")).toHaveText("Finished", { timeout: 15_000 });
      await expect(by("result")).toBeVisible();
    } else {
      await expect(by("clock")).toHaveClass(/\bover\b/, { timeout: 10_000 });
      await expect(by("status")).toHaveText("Running");
    }

    const exportLog = async (name: string) => {
      const download = page.waitForEvent("download");
      await by("dl-json").click();
      const path = testInfo.outputPath(name);
      await (await download).saveAs(path);
      return JSON.parse(readFileSync(path, "utf8"));
    };
    const log = await exportLog("timeout-log.json");
    if (!clock.ends) {
      expect(log.result).toBeNull();
      return;
    }
    expect(log.result).toEqual({
      reason: "timeout", winners: [1], final_prestige: [0, 0], purchased_cards: [0, 0], timed_out_seat: 0,
    });

    await by("btn-settings").click();
    await by(`restore-${log.game_id}`).click();
    await expect(by("toast")).toContainText("Restored the finished game");
    await expect(by("status")).toHaveText("Finished");
    const restored = await exportLog("restored-log.json");
    expect([restored.game_id, restored.result]).toEqual([log.game_id, log.result]);
  });
}

test("replacement preserves pending tournament time without a state poll", async ({ page }, testInfo) => {
  // The real transport and worker, without app.js polling.
  await page.goto("/setup.json");
  await page.addScriptTag({ url: "/transport.js" });
  const games = await page.evaluate(async () => {
    const { api, exportLog } = window as unknown as {
      api(path: string, body?: unknown): Promise<any>;
      exportLog(kind: string, seat: number): Promise<{ name: string; text: string }>;
    };
    const config = await api("/api/config");
    const games = [];
    for (const seconds of [60, 1]) {
      await api("/api/match", {
        seats: [{ kind: "human" }, { kind: "agent", actor: config.actors[0].label, ponder: false }],
        time_control: { kind: "bank", seconds }, show_analysis: false, seed: "7",
      });
      const ready = await api("/api/state");
      await api("/api/start", { match_id: ready.match_id });
      const delay = Promise.withResolvers<void>();
      setTimeout(delay.resolve, seconds === 60 ? 250 : 1_200);
      await delay.promise;
      await api("/api/restore", { game_id: ready.settings.game_id });
      games.push({ seconds, state: await api("/api/state"), log: JSON.parse((await exportLog("json", 0)).text) });
    }
    return games;
  });
  for (const { seconds, state, log } of games) {
    expect(state.status).toBe(seconds === 60 ? "paused" : "finished");
    expect(log.pending_elapsed_ms).toBeGreaterThanOrEqual(200);
    expect(state.clock.remaining_ms[0]).toBe(seconds * 1000 - log.pending_elapsed_ms);
    expect(state.clock.running).toBe(false);
    expect(log.result).toEqual(seconds === 60 ? null : {
      reason: "timeout", winners: [1], final_prestige: [0, 0], purchased_cards: [0, 0], timed_out_seat: 0,
    });
    writeFileSync(testInfo.outputPath(`pending-${seconds}.json`), JSON.stringify(log));
  }
});

test("resuming an exhausted AI turn cannot log a late evaluation as its choice", async ({ page }) => {
  const by = (id: string) => page.getByTestId(id);
  await page.goto("/#/play");
  await by("set-seat-0").selectOption("agent:Lapis");
  await by("set-seat-1").selectOption("human");
  await by("set-agent-seconds").fill("1");
  await by("set-analysis").check();
  await by("set-create").click();
  await expect(by("settings")).toBeHidden();
  // The whole per-turn allowance is already spent, so no timing threshold decides the outcome.
  const log = await page.evaluate(async () => {
    const { exportLog } = window as unknown as {
      exportLog(format: string, seat: number): Promise<{ text: string }>;
    };
    return JSON.parse((await exportLog("json", 0)).text);
  });
  log.pending_elapsed_ms = 1000;
  await by("btn-settings").click();
  await by("restore-advanced").click();
  await by("restore-file").setInputFiles({
    name: "exhausted.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(log)),
  });
  await by("restore-upload").click();
  await expect(by("btn-pause")).toHaveText("Resume");
  await by("btn-pause").click();
  await expect(by("btn-confirm")).toBeVisible();
  await expect(by("log-1")).toContainText("no search report");
});
