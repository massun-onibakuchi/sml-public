// Browser E2E over the built site (web/dist), served with the production headers.
// Prepare with `npm run e2e:prepare` (trained actors + engine and site build).
//   npx playwright test                       every project available on this host
//   npx playwright test --project=firefox     one browser

import { defineConfig, devices } from "@playwright/test";

const port = 8781;

export default defineConfig({
  testDir: "tests",
  testMatch: "*.spec.ts",
  timeout: 10 * 60_000,
  expect: { timeout: 30_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: { baseURL: `http://127.0.0.1:${port}/`, acceptDownloads: true, actionTimeout: 30_000, trace: "retain-on-failure" },
  webServer: {
    command: `node scripts/serve.mjs ${port}`,
    port,
    reuseExistingServer: false,
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "firefox", use: { ...devices["Desktop Firefox"] } },
    { name: "webkit", use: { ...devices["Desktop Safari"] } },
    // Edge is Chromium with its own build: run where the msedge channel is installed.
    { name: "msedge", use: { ...devices["Desktop Edge"], channel: "msedge" } },
    { name: "android", use: { ...devices["Pixel 7"] } },
    { name: "ios", use: { ...devices["iPhone 15"] } },
  ],
});
