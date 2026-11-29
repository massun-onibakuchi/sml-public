// Run bench.html in a Playwright browser against a served web/dist and print its JSON:
//   node scripts/bench-browser.mjs [URL] [--browser chromium|firefox|webkit] [--headed]
//     [--cpu-throttle N]   Chromium only: slow the CPU N times, a rough phone stand-in
// WebGPU needs a GPU-backed browser: headless Chromium may offer no adapter, or a slow one.

import { chromium, firefox, webkit } from "@playwright/test";

const option = (name, fallback) => {
  const index = process.argv.indexOf(name);
  return index === -1 ? fallback : process.argv[index + 1];
};
const url = process.argv.find((arg) => arg.startsWith("http")) ?? "http://127.0.0.1:8780/bench.html";
const type = { chromium, firefox, webkit }[option("--browser", "chromium")];
const browser = await type.launch({
  headless: !process.argv.includes("--headed"),
  args: type === chromium ? ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU"] : [],
});
const page = await browser.newPage();
const throttle = Number(option("--cpu-throttle", 1));
if (throttle > 1) {
  const session = await page.context().newCDPSession(page);
  await session.send("Emulation.setCPUThrottlingRate", { rate: throttle });
}
await page.goto(url);
await page.waitForFunction(() => "benchResult" in globalThis, null, { timeout: 15 * 60_000 });
console.log(JSON.stringify(await page.evaluate(() => globalThis.benchResult), null, 1));
await browser.close();
