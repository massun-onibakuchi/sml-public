import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Page } from "@playwright/test";

interface Choice {
  key: string;
  phase: string;
  family?: string;
}

interface State {
  match_id: number;
  status: string;
  error: string | null;
  revision: number;
  perspective: number;
  board: { current_player: number };
  settings: { game_id: string };
  choices: Choice[];
  result: { reason: string; winners: number[] } | null;
}

interface LogStep {
  actor: number;
  refill_card: number | null;
  choice: { family?: string; tier?: number; card?: number | null };
}

async function state(page: Page): Promise<State> {
  return page.evaluate(() => (globalThis as unknown as { api(path: string): Promise<State> }).api("/api/state"));
}

async function humanTurn(page: Page): Promise<State> {
  for (;;) {
    const current = await state(page);
    if (current.status === "finished" || current.choices.length > 0) return current;
    await page.waitForTimeout(100);
  }
}

// A purchase when legal (ends the game sooner), else the first choice.
async function playByApi(page: Page, current: State): Promise<void> {
  const choice = current.choices.find((item) => item.family?.startsWith("buy")) ?? current.choices[0];
  await page.evaluate(
    ({ key, revision, match_id }) => (globalThis as unknown as { api(path: string, body: object): Promise<unknown> })
      .api("/api/play", { key, revision, match_id }),
    { key: choice.key, revision: current.revision, match_id: current.match_id },
  );
}

test("a human plays, reviews and exports a whole game", async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  const by = (id: string) => page.getByTestId(id);
  await page.goto("/");

  await by("btn-custom").click();
  await expect(by("settings")).toBeVisible();
  await expect(by("web-backend")).toHaveValue("auto");
  await by("set-human-seconds").fill("600");
  await by("set-agent-seconds").fill("1");
  await by("set-advanced").click();
  await by("set-ponder").uncheck();
  await expect(by("set-seat-0")).toHaveValue("human");
  await by("set-seed").fill("7");
  await by("set-create").click();
  await expect(by("settings")).toBeHidden({ timeout: 60_000 });
  await by("btn-start").click();
  await expect(by("status")).toHaveText("Running");

  await humanTurn(page);
  // Compose once the board shows the decision.
  await expect(by("btn-confirm")).toBeVisible();
  if (testInfo.project.name === "android" || testInfo.project.name === "ios") {
    await by("btn-pause").click();
    await expect(by("btn-pause")).toHaveText("Resume");
    await expect(by("seedbar")).toBeHidden();
    await expect(by("status")).toBeHidden();
    await expect(by("btn-start")).toBeHidden();
    const topbar = page.locator(".topbar");
    await expect(topbar).toHaveCSS("flex-wrap", "nowrap");
    expect((await topbar.boundingBox())?.height).toBeLessThan(52);
    await by("btn-pause").click();
  }
  while (await by("btn-confirm").isDisabled()) {
    await page.locator('[data-testid^="bank-"].pickable').first().click();
  }
  await by("btn-confirm").click();
  await expect(page.getByTestId(/^log-/).first()).toBeVisible();

  let current = await humanTurn(page);
  await expect(by("btn-confirm")).toBeVisible();
  await by("market-0").click();
  await by("menu-reserve").click();
  await expect.poll(async () => (await state(page)).revision).not.toBe(current.revision);

  // The draw is revealed to its owner, not in the replayable action.
  current = await humanTurn(page);
  const reserves = by(`p${current.perspective}-reserves`).locator("[data-card]");
  await expect(reserves).toHaveCount(1);
  await expect(by("deck-2")).toBeEnabled();
  await by("deck-2").click();
  await expect(by("card-menu")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(by("card-menu")).toBeHidden();
  await expect(reserves).toHaveCount(1);
  await by("deck-2").click();
  await by("menu-reserve").click();
  const peek = by(`p${current.perspective}-reserves`).getByRole("button", { name: /Peek privately/ });
  await expect(peek).toBeVisible();
  await expect(reserves).toHaveCount(1);

  if (testInfo.project.name === "android" || testInfo.project.name === "ios") {
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    await expect(by("composer")).toBeInViewport();
    await expect(by("market-0")).toBeInViewport();
  }

  for (;;) {
    current = await humanTurn(page);
    if (current.status === "finished") break;
    await playByApi(page, current);
  }
  await expect(by("result")).toContainText("Game over");
  const gameId = current.settings.game_id;

  await by("btn-first").click();
  await expect(by("review-label")).toContainText("Reviewing position 0");
  await by("btn-forward").click();
  await expect(by("review-label")).toContainText("Reviewing position 1");
  await by("btn-live").click();

  await page.evaluate(() => {
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        async write([item]: ClipboardItem[]) {
          if (!navigator.userActivation.isActive) throw new Error("missing user activation");
          const blob = await item.getType("text/plain");
          document.body.dataset.copiedLog = await blob.text();
        },
      },
    });
  });
  await by("btn-copy-json").click();
  await expect(by("toast")).toHaveText("Copied the JSON log.");
  const copied = JSON.parse((await page.locator("body").getAttribute("data-copied-log"))!);
  expect(copied.game_id).toBe(gameId);

  await page.evaluate(() => {
    navigator.clipboard.write = async () => { throw new DOMException("denied", "NotAllowedError"); };
  });
  await by("btn-copy-json").click();
  await expect(by("toast")).toContainText("Use the .json download instead");

  const download = page.waitForEvent("download");
  await by("dl-json").click();
  const path = testInfo.outputPath("match-log.json");
  await (await download).saveAs(path);
  const log = JSON.parse(readFileSync(path, "utf8"));
  expect(log).toEqual(copied);
  expect(log.result).toEqual(current.result);
  const blind = (log.steps as LogStep[]).find((step) => step.actor === 0 && step.choice.family === "reserve_blind");
  expect(blind?.choice.tier).toBe(2);
  expect(blind?.choice.card).toBeNull();
  expect(blind?.refill_card).toBeNull();

  await by("btn-settings").click();
  await by(`restore-${gameId}`).click();
  await expect(by("status")).toHaveText("Finished");
  await expect(by("toast")).toContainText("Restored the finished game");

  if (process.env.SML_NATIVE_VERIFY === "1") {
    const repo = join(process.cwd(), "..");
    const output = execFileSync("uv", ["run", "--no-sync", "python", "web/tests/verify_match_log.py",
      path],
    { cwd: repo, encoding: "utf8" });
    const restored = JSON.parse(output.trim().split("\n").at(-1) as string);
    expect(restored.status).toBe("finished");
    expect(restored.steps).toBe(log.steps.length);
    expect(restored.result).toEqual(log.result);
  }
  expect(errors).toEqual([]);
});

test("an untimed ponder returns at memory pressure without playing the human's move", async ({ page }) => {
  const by = (id: string) => page.getByTestId(id);
  await page.goto("/#/play");
  await by("set-seat-0").selectOption("human");
  await by("set-seat-1").selectOption("agent:Tonkotsu");
  await by("set-advanced").click();
  await by("set-ponder").check();
  await by("set-analysis").check();
  await by("set-seed").fill("20261124501");
  await by("set-create").click();
  await by("btn-start").click();
  await expect.poll(async () => {
    const s = await state(page) as State & { thinking: { live: { search_end?: string } | null } };
    return s.thinking.live?.search_end;
  }, { timeout: 120_000 }).toBe("memory");
  const s = await state(page);
  expect(s.board.current_player).toBe(0);
  expect(s.choices.length).toBeGreaterThan(1);
  await playByApi(page, s);
  await expect.poll(async () => (await state(page) as State & { log: { search: unknown }[] })
    .log.some(step => step.search !== null)).toBe(true);
});

test("Tonkotsu and Lapis play searched moves in the same match", async ({ page }) => {
  const by = (id: string) => page.getByTestId(id);
  await page.goto("/#/play");
  for (const [seat, actor] of ["Tonkotsu", "Lapis"].entries()) {
    await by(`set-seat-${seat}`).selectOption(`agent:${actor}`);
  }
  await by("set-agent-seconds").fill("1");
  await by("set-timeout").selectOption("flag");
  await by("set-analysis").check();
  await by("set-create").click();
  await by("btn-start").click();

  // Forced moves don't count: require search from both seats.
  await expect.poll(async () => {
    const current = await state(page) as State & { log: { search?: { root_visits: number; seat: number } }[] };
    expect(current.error, "AI vs AI match error").toBeNull();
    return [...new Set(current.log.flatMap(({ search }) => search && search.root_visits > 0 ? [search.seat] : []))].sort();
  }).toEqual([0, 1]);
  await by("btn-pause").click();
  await expect(by("btn-pause")).toHaveText("Resume");

  // At the opening only one agent has searched.
  type Report = { seat: number; seat_value?: number };
  const paused = await state(page) as State & { log: { search: Report | null }[]; thinking: { live: Report | null } };
  const reports = [...paused.log.map((step) => step.search), paused.thinking.live].flatMap((r) => {
    if (r?.seat_value === undefined) return [];
    const p1Win = (1 + (r.seat === 0 ? r.seat_value : -r.seat_value)) / 2;
    return [{ seat: r.seat, percent: `${(p1Win * 100).toFixed(0)}%` }];
  });
  await expect(by("win-estimate")).toHaveText([0, 1].map((seat) => reports.findLast((r) => r.seat === seat)!.percent));
  await by("btn-first").click();
  await expect(by("win-estimate")).toHaveText([0, 1].map((seat) => seat === reports[0].seat ? reports[0].percent : "—"));
});

test("a rejected game file leaves the current game resumable", async ({ page }) => {
  const by = (id: string) => page.getByTestId(id);
  await page.goto("/#/play");
  await by("set-seat-1").selectOption("human");
  await by("set-create").click();
  await by("btn-start").click();
  await expect(by("status")).toHaveText("Running");
  const before = await state(page);
  await by("btn-settings").click();
  await by("restore-advanced").click();
  await by("restore-file").setInputFiles({
    name: "not-a-match.json", mimeType: "application/json", buffer: Buffer.from("{}"),
  });
  await by("restore-upload").click();
  await expect(by("set-error")).toContainText("Restore failed");
  await by("set-cancel").click();
  await expect(by("btn-pause")).toHaveText("Resume");
  await by("btn-pause").click();
  await expect(by("status")).toHaveText("Running");
  const resumed = await state(page);
  expect(resumed.settings.game_id).toBe(before.settings.game_id);
  expect(resumed.choices).toEqual(before.choices);
  await playByApi(page, resumed);
  await expect.poll(async () => (await state(page)).revision).toBeGreaterThan(before.revision);
});
