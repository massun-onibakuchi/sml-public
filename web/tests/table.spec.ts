import { expect, test, type Page } from "@playwright/test";
import { contrast, distance, simulate, type Rgb, type Vision } from "./palette-metrics.ts";

interface State {
  match_id: number;
  status: string;
  choices: unknown[];
}

const by = (page: Page, id: string) => page.getByTestId(id);

async function state(page: Page): Promise<State> {
  return page.evaluate(() => (globalThis as unknown as { api(path: string): Promise<State> }).api("/api/state"));
}

async function humanFirst(page: Page): Promise<void> {
  await expect(by(page, "settings")).toBeVisible();
  await by(page, "set-human-seconds").fill("600");
  await by(page, "set-agent-seconds").fill("1");
  await by(page, "set-advanced").click();
  await by(page, "set-seed").fill("7");
  await by(page, "set-create").click();
  await expect(by(page, "settings")).toBeHidden({ timeout: 60_000 });
  await by(page, "btn-start").click();
  await expect(by(page, "btn-confirm")).toBeVisible({ timeout: 60_000 });
  await expect.poll(async () => (await state(page)).choices.length).toBeGreaterThan(0);
}

async function supports3d(page: Page): Promise<boolean> {
  return page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2", { failIfMajorPerformanceCaveat: true });
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return gl !== null;
  });
}

async function require3d(page: Page): Promise<void> {
  test.skip(!(await supports3d(page)), "hardware WebGL 2 unavailable");
  await expect(page.locator(".table-canvas")).toBeVisible();
}

test("the player can use the 2D board and switch views mid-decision on a capable device", async ({ page }) => {
  await page.goto("/#/play");
  await humanFirst(page);
  if (!(await supports3d(page))) {
    await expect(by(page, "btn-table-3d")).toHaveAttribute("aria-pressed", "false");
    await expect(page.locator("#market [data-testid^='market-']")).toHaveCount(12);
    await page.locator('#bank [data-testid^="bank-"].pickable').first().click();
    await expect(by(page, "token-count")).toContainText("0 → 1");
    return;
  }
  await expect(by(page, "btn-table-3d")).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".table-canvas")).toBeVisible();

  const pickable = page.locator('.table-overlay [data-testid^="bank-"].pickable').first();
  const color = (await pickable.getAttribute("data-testid"))!.slice("bank-".length);
  await pickable.focus();
  await page.keyboard.press("Enter");
  await expect(by(page, "token-count")).toContainText("0 → 1");

  await by(page, "btn-table-3d").click();
  await expect(page.locator("body")).not.toHaveClass(/table-view/);
  await expect(page.locator(`#bank [data-testid="bank-${color}"] .badge`)).toHaveText("+1");
  await expect(page.locator(".table-canvas")).toHaveCount(0);
  await page.reload();
  await humanFirst(page);
  await expect(by(page, "btn-table-3d")).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator("body")).not.toHaveClass(/table-view/);

  await by(page, "btn-table-3d").click();
  await expect(page.locator("body")).toHaveClass(/table-view/);
  await expect(page.locator('.table-overlay [data-testid^="market-"][data-card]')).toHaveCount(12);
  await expect(page.locator('.table-overlay [data-testid^="noble-"]')).toHaveCount(3);
  await expect(page.locator("#market").locator("*")).toHaveCount(0);
});

test("a failed 3D render returns to 2D and the switch can reopen 3D", async ({ page }) => {
  await page.goto("/#/play");
  await humanFirst(page);
  await require3d(page);

  await page.locator('.table-overlay [data-testid^="bank-"].pickable').first().evaluate((chip: HTMLButtonElement) => {
    const card = document.querySelector<HTMLElement>('.table-overlay [data-testid^="market-"]')!;
    card.setAttribute = () => { throw new Error("injected 3D render failure"); };
    chip.click();
  });

  const toggle = by(page, "btn-table-3d");
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator(".table-canvas")).toHaveCount(0);
  await expect(by(page, "token-count")).toContainText("0 → 1");
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".table-canvas")).toBeVisible();
});

test("a taken chip touched in the hand goes back to the bank", async ({ page }) => {
  await page.goto("/#/play");
  await humanFirst(page);
  await require3d(page);
  const pickable = page.locator('.table-overlay [data-testid^="bank-"].pickable');
  const first = (await pickable.first().getAttribute("data-testid"))!.slice("bank-".length);
  await pickable.first().click();
  await page.locator('.table-overlay [data-testid^="bank-"].pickable').nth(1).click();
  await expect(by(page, "token-count")).toContainText("0 → 2");

  await by(page, `taking-${first}`).click();
  await expect(by(page, "token-count")).toContainText("0 → 1");
  await expect(by(page, `taking-${first}`)).toHaveCount(0);

  await by(page, "btn-undo").click();
  await expect(by(page, "token-count")).toContainText("0 → 2");
  await expect(by(page, `taking-${first}`)).toHaveCount(1);
});

interface Decision {
  revision: number;
  match_id: number;
  perspective: number;
  choices: { key: string; family?: string; delta?: number[] }[];
  board: { players: { tokens: number[] }[] };
}

async function decision(page: Page): Promise<Decision> {
  return page.evaluate(() => (globalThis as unknown as { api(path: string): Promise<Decision> }).api("/api/state"));
}

const GEMS = ["white", "blue", "green", "red", "black", "gold"];

async function nineHeld(page: Page): Promise<number[]> {
  for (let turn = 0; turn < 3; turn += 1) {
    const current = await decision(page);
    const take = current.choices.find((choice) => choice.family === "take"
      && choice.delta!.filter((count) => count === 1).length === 3 && choice.delta!.every((count) => count >= 0))!;
    await page.evaluate(({ key, revision, match_id }) => (globalThis as unknown as { api(path: string, body: object): Promise<unknown> })
      .api("/api/play", { key, revision, match_id }), { key: take.key, revision: current.revision, match_id: current.match_id });
    await expect.poll(async () => {
      const next = await decision(page);
      return next.revision !== current.revision && next.choices.length > 0;
    }, { timeout: 60_000 }).toBe(true);
  }
  const shown = await decision(page);
  const held = shown.board.players[shown.perspective].tokens;
  expect(held.reduce((total, count) => total + count, 0)).toBe(9);
  await expect(by(page, "btn-confirm")).toBeVisible();
  return held;
}

const pickable = (page: Page) => page.locator('.table-overlay [data-testid^="bank-"].pickable').evaluateAll(
  (nodes) => nodes.map((node) => (node as HTMLElement).dataset.testid!.slice("bank-".length)));

async function overTheLimit(page: Page, held: number[]): Promise<{ taken: string[]; given: string[] }> {
  const taken: string[] = [];
  while (taken.length < 3) {
    const color = (await pickable(page)).find((name) => !taken.includes(name))!;
    await by(page, `bank-${color}`).click();
    taken.push(color);
  }
  await expect(by(page, "token-count")).toContainText("9 → 12");
  const pool = GEMS.flatMap((name, index) => Array<string>(held[index]).fill(name));
  const given = [...pool.filter((item) => !taken.includes(item)), ...pool.filter((item) => taken.includes(item))].slice(0, 2);
  for (const name of given) await by(page, `return-${name}`).click();
  await expect(by(page, "token-count")).toContainText("9 → 10");
  await expect(by(page, "btn-confirm")).toBeEnabled();
  return { taken, given };
}

test("editing an over-limit take preserves the two selected returns", async ({ page }) => {
  await page.goto("/#/play");
  await humanFirst(page);
  await require3d(page);
  const { taken, given } = await overTheLimit(page, await nineHeld(page));

  await by(page, `taking-${taken[2]}`).click();
  await expect(by(page, "btn-confirm")).toBeDisabled();
  await by(page, `bank-${taken[2]}`).click();
  for (const color of new Set(given)) await expect(by(page, `giving-${color}`)).toBeVisible();
  await expect(by(page, "token-count")).toContainText("9 → 10");
  await expect(by(page, "btn-confirm")).toBeEnabled();
});

test("a take is ready when its net change is legal, however it was composed", async ({ page }) => {
  await page.goto("/#/play");
  await humanFirst(page);
  await require3d(page);
  const held = await nineHeld(page);
  // Wide tables confirm from the dock once something is drafted; phones use the composer.
  const wide = page.viewportSize()!.width > 900;
  const dock = by(page, "table-confirm");
  await expect(dock).toHaveCount(0);

  // At nine tokens, one token is a whole take: three taken, two given back.
  const one = (await pickable(page))[0];
  await by(page, `bank-${one}`).click();
  await expect(by(page, "token-count")).toContainText("9 → 10");
  await expect(by(page, "btn-confirm")).toBeEnabled();
  if (wide) await expect(dock).toBeEnabled();
  else await expect(dock).toHaveCount(0);
  await by(page, `draft-take-${one}`).click();
  await expect(by(page, "btn-confirm")).toBeDisabled();
  await expect(dock).toHaveCount(0);

  // Two returns where one is due: refused.
  const { taken, given } = await overTheLimit(page, held);
  await by(page, `taking-${taken[2]}`).click();
  await expect(by(page, "btn-confirm")).toBeDisabled();
  if (wide) await expect(dock).toBeDisabled();
  await expect(by(page, "hint")).toContainText("more than the 1 over the limit");
  // Keeping one makes it legal.
  await by(page, `giving-${given[1]}`).click();
  await expect(by(page, "token-count")).toContainText("9 → 10");
  await expect(by(page, "btn-confirm")).toBeEnabled();
  const before = await decision(page);
  await (wide ? dock : by(page, "btn-confirm")).click();
  await expect.poll(async () => {
    const after = await decision(page);
    return after.revision !== before.revision
      ? after.board.players[before.perspective].tokens.reduce((total, count) => total + count, 0) : null;
  }).toBe(10);

  // At ten tokens, taking nothing is a pass.
  await expect.poll(async () => (await decision(page)).choices.length, { timeout: 60_000 }).toBeGreaterThan(0);
  await expect(by(page, "btn-confirm")).toHaveText("Take nothing");
  await expect(by(page, "btn-confirm")).toBeEnabled();
  const ten = await decision(page);
  await by(page, "btn-confirm").click();
  await expect.poll(async () => {
    const after = await decision(page);
    return after.revision !== ten.revision
      ? after.board.players[ten.perspective].tokens.reduce((total, count) => total + count, 0) : null;
  }).toBe(10);
});

test("the confirm dock stays inside the table on the narrowest wide layout, covering no piece", async ({ page }) => {
  await page.setViewportSize({ width: 901, height: 700 });
  await page.goto("/#/play");
  await humanFirst(page);
  await require3d(page);
  await nineHeld(page);
  // The dock's longest label.
  const taken: string[] = [];
  while (taken.length < 3) {
    const color = (await pickable(page)).find((name) => !taken.includes(name))!;
    await by(page, `bank-${color}`).click();
    taken.push(color);
  }
  await expect(by(page, "token-count")).toContainText("9 → 12");
  await expect(by(page, "table-confirm")).toBeDisabled();
  await page.waitForTimeout(500);
  const dock = (await page.locator(".table-dock").boundingBox())!;
  const table = (await page.locator(".table-overlay").boundingBox())!;
  expect(dock.x).toBeGreaterThanOrEqual(table.x);
  expect(dock.y).toBeGreaterThanOrEqual(table.y);
  expect(dock.x + dock.width).toBeLessThanOrEqual(table.x + table.width);
  expect(dock.y + dock.height).toBeLessThanOrEqual(table.y + table.height);
  // No actionable proxy lies under it.
  const overlaps = await page.locator(".table-overlay .table-proxy").evaluateAll((nodes, box) => nodes
    .map((node) => ({ id: (node as HTMLElement).dataset.testid, rect: node.getBoundingClientRect() }))
    .filter(({ rect }) => rect.width > 0 && rect.left < box.x + box.width && rect.right > box.x
      && rect.top < box.y + box.height && rect.bottom > box.y)
    .map(({ id }) => id), dock);
  expect(overlaps).toEqual([]);
});

test("an idle 3D table draws no frames", async ({ page }) => {
  await page.addInitScript(() => {
    const request = window.requestAnimationFrame.bind(window);
    const counter = globalThis as unknown as { frameRequests: number };
    counter.frameRequests = 0;
    window.requestAnimationFrame = (callback) => {
      counter.frameRequests += 1;
      return request(callback);
    };
  });
  await page.goto("/#/play");
  await humanFirst(page);
  await require3d(page);
  // Let arrival motion settle (slower on a busy host).
  await page.mouse.move(0, 0);
  const frames = () => page.evaluate(() => (globalThis as unknown as { frameRequests: number }).frameRequests);
  await expect.poll(async () => {
    const start = await frames();
    await page.waitForTimeout(500);
    return (await frames()) - start;
  }, { timeout: 15_000 }).toBe(0);
  const before = await frames();
  await page.waitForTimeout(2000);
  expect((await frames()) - before).toBe(0);
});

test("the board palette meets its contrast and distinguishability floors", async ({ page }) => {
  await page.goto("/colors.html");
  const gems = ["white", "blue", "green", "red", "black", "gold"];
  const pairs = [
    ...["ink-0", "ink-1", "ink-2"].flatMap((bg) => [["text", bg], ["text-muted", bg]]),
    ...["accent", "ok", "caution", "danger"].map((fg) => [fg, "ink-1"]),
    ["text", "lapis-700"], ...["ok", "caution", "danger", "info", "done"].map((name) => ["text", `${name}-ground`]),
    ["caution", "caution-ground"], ["pyrite", "lapis-900"],
    ...["parchment", "parchment-shade", "noble-face", ...gems.slice(0, 5).map((name) => `gem-${name}-tint`)].map((bg) => ["paper-ink", bg]),
    ...gems.map((name) => [`gem-${name}-ink`, `gem-${name}`]),
  ];
  const names = [...new Set([...pairs.flat(), ...gems.map((name) => `gem-${name}`)])];
  const values = await page.evaluate((tokens) => {
    const style = getComputedStyle(document.documentElement);
    const ctx = document.createElement("canvas").getContext("2d")!;
    return Object.fromEntries(tokens.map((name) => {
      const color = style.getPropertyValue(`--${name}`).trim();
      if (!CSS.supports("color", color)) throw new Error(`invalid palette token: --${name}`);
      ctx.fillStyle = color;
      return [name, ctx.fillStyle];
    }));
  }, names);
  const rgb = (name: string): Rgb => {
    const value = values[name];
    expect(value, name).toMatch(/^#[0-9a-f]{6}$/i);
    return [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16) / 255) as Rgb;
  };
  for (const [fg, bg] of pairs) expect(contrast(rgb(fg), rgb(bg)), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
  for (const vision of ["typical", "deuteranopia", "protanopia", "tritanopia"] as Vision[]) {
    gems.forEach((a, i) => gems.slice(i + 1).forEach((b) =>
      expect(distance(simulate(rgb(`gem-${a}`), vision), simulate(rgb(`gem-${b}`), vision)), `${vision}: ${a} / ${b}`).toBeGreaterThanOrEqual(0.10)));
  }
});
