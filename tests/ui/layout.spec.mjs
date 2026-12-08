import { test, expect, ready, pickSeed, expectNoOverflow } from "./fixtures.mjs";

for (const path of ["/", "/study.html"]) {
  test("breakpoints: " + path + " has no overflow at 320/375/768/1440 CSS px", async ({ page }) => {
    for (const width of [320, 375, 768, 1440]) {
      await page.setViewportSize({ width, height: 900 }); await ready(page, path);
      await expectNoOverflow(page, width);
      if (path === "/study.html") await page.getByRole("button", { name: "I agree, start" }).click();
      await pickSeed(page); await expectNoOverflow(page, width);
      if (path === "/study.html") await page.getByRole("button", { name: "Show the two lists" }).click();
      await expect(page.locator(".md-result")).toHaveCount(10); await expectNoOverflow(page, width);
    }
  });
}

test("live resize: open search and partial form retain state, focus and usable menu", async ({ page }) => {
  for (const path of ["/", "/study.html"]) {
    await page.setViewportSize({ width: 1440, height: 900 }); await ready(page, path);
    if (path === "/study.html") await page.getByRole("button", { name: "I agree, start" }).click();
    else await page.getByRole("radio", { name: /^Baseline/ }).check();
    const calmer = page.getByRole("button", { name: /^Calmer/ }); await calmer.click();
    const input = page.getByRole("combobox"); await input.fill("Synthetic track 10");
    await expect(page.getByRole("option").first()).toBeVisible();
    const active = await input.getAttribute("aria-activedescendant");
    const initialScroll = await page.evaluate(() => scrollY);
    for (const width of [768, 375, 768, 1440]) {
      await page.setViewportSize({ width, height: 900 }); await expectNoOverflow(page, width);
      await expect(input).toHaveValue("Synthetic track 10"); await expect(input).toBeFocused();
      await expect(input).toHaveAttribute("aria-expanded", "true"); await expect(input).toHaveAttribute("aria-activedescendant", active);
      await expect(calmer).toHaveAttribute("data-state", "like");
      if (path === "/") await expect(page.getByRole("radio", { name: /^Baseline/ })).toBeChecked();
      expect(await page.evaluate(() => scrollY)).toBe(initialScroll);
    }
    await input.press("Escape"); await expect(input).toHaveAttribute("aria-expanded", "false");
    await input.press("ArrowDown"); await input.press("Enter");
    await expect(input).toHaveValue(/^Synthetic track 10/); await expect(input).toHaveAttribute("aria-expanded", "false");
    await input.press("Tab"); await expect(page.getByRole("button", { name: "Pick a random track" })).toBeFocused();
    await page.getByRole("button", { name: "Pick a random track" }).click(); await expect(input).toHaveValue(/^Synthetic track /);
  }
});

// Added by the 2026-12-08 pass (#268): states that arrived after the first pass.
test("breakpoints: link box, study resume and All done have no overflow at 320/375/768/1440 CSS px", async ({ page }) => {
  for (const width of [320, 375, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await ready(page); await pickSeed(page);
    await page.getByRole("button", { name: "Copy link to these results" }).click();
    await expect(page.getByRole("textbox", { name: "Link to these results", includeHidden: true })).toHaveValue(page.url());
    await expectNoOverflow(page, width);
  }
  await ready(page, "/study.html"); await page.getByRole("button", { name: "I agree, start" }).click();
  await pickSeed(page); await page.getByRole("button", { name: "Show the two lists" }).click();
  await page.getByRole("button", { name: /^Thumbs up/ }).first().click();
  page.on("dialog", dialog => dialog.accept());
  for (const width of [320, 375, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 }); await ready(page, "/study.html");
    await expect(page.getByRole("button", { name: "Resume my session" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Start over" })).toBeVisible();
    await expectNoOverflow(page, width);
  }
  await page.getByRole("button", { name: "Resume my session" }).click();
  for (let number = 1; number <= 5; number += 1) {
    if (number > 1) { await pickSeed(page); await page.getByRole("button", { name: "Show the two lists" }).click(); }
    for (const button of await page.getByRole("button", { name: /^Thumbs up/ }).all()) {
      if (await button.getAttribute("aria-pressed") !== "true") await button.click();
    }
    await page.getByRole("radio", { name: "No preference", exact: true }).check();
    await page.getByRole("button", { name: number === 5 ? "Finish" : "Next task", exact: true }).click();
  }
  await expect(page.getByRole("heading", { name: "All done, thank you" })).toBeVisible();
  for (const width of [320, 375, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 }); await expectNoOverflow(page, width);
    await expect(page.getByRole("button", { name: "Export my ratings" })).toBeVisible();
  }
});

test("rotation mid-query: swapping orientation keeps query, active option, quality and focus", async ({ page }) => {
  const start = page.viewportSize();
  const turned = { width: start.height, height: start.width };
  for (const path of ["/", "/study.html"]) {
    await page.setViewportSize(start); await ready(page, path);
    if (path === "/study.html") await page.getByRole("button", { name: "I agree, start" }).click();
    const calmer = page.getByRole("button", { name: /^Calmer/ }); await calmer.click();
    const input = page.getByRole("combobox"); await input.fill("Synthetic track 10"); await input.press("ArrowDown");
    const active = await input.getAttribute("aria-activedescendant");
    expect(active).toBeTruthy();
    for (const viewport of [turned, start]) {
      await page.setViewportSize(viewport); await expectNoOverflow(page, viewport.width);
      await expect(input).toHaveValue("Synthetic track 10"); await expect(input).toBeFocused();
      await expect(input).toHaveAttribute("aria-expanded", "true"); await expect(input).toHaveAttribute("aria-activedescendant", active);
      await expect(calmer).toHaveAttribute("data-state", "like");
    }
    await input.press("Enter");
    await expect(input).toHaveValue("Synthetic track 101 — artist1"); await expect(input).toHaveAttribute("aria-expanded", "false");
  }
});

test("short and very wide viewports: 1280x600, 1024x500 and 2560 px keep results reachable and the column bounded", async ({ page }) => {
  // A study rating is kept for resuming, so later study loads leave through the prompt and start over.
  page.on("dialog", dialog => dialog.accept());
  for (const path of ["/", "/study.html"]) {
    for (const [pass, viewport] of [{ width: 1280, height: 600 }, { width: 1024, height: 500 }, { width: 2560, height: 1200 }].entries()) {
      await page.setViewportSize(viewport); await ready(page, path);
      if (path === "/study.html" && pass > 0) await page.getByRole("button", { name: "Start over" }).click();
      if (path === "/study.html") await page.getByRole("button", { name: "I agree, start" }).click();
      await pickSeed(page);
      if (path === "/study.html") await page.getByRole("button", { name: "Show the two lists" }).click();
      await expect(page.locator(".md-result")).toHaveCount(10); await expectNoOverflow(page, viewport.width);
      // The column keeps a readable measure instead of stretching across a wide screen.
      const column = await page.locator(".md-demo").evaluate(element => element.getBoundingClientRect().width);
      expect(column).toBeLessThanOrEqual(44 * 16);
      const last = page.locator(".md-result").last().getByRole("button", { name: /^Thumbs up/ });
      await last.scrollIntoViewIfNeeded(); await expect(last).toBeInViewport();
      await last.click(); await expect(last).toHaveAttribute("aria-pressed", "true");
    }
  }
});
