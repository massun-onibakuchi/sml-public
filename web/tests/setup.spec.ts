import { expect, test } from "@playwright/test";

test("the worker refuses a stale staged setup", async ({ context, page }) => {
  await context.route("**/setup.json", async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), setup_contract: "obsolete" } });
  });
  await page.goto("/");
  await expect(page.locator("#start-error")).toContainText("setup.json is not sml-web-setup-");
  await expect(page.getByTestId("btn-custom")).toBeDisabled();
});
