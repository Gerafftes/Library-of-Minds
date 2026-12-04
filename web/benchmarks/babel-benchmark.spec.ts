import { expect, test } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import { configureSearch, enterSearch, exportSearch, searchButton, status } from '../tests/search-support';

test('compares v1 and Q8 random search on the same tasks @benchmark', async ({ page, browser, browserName, isMobile }, testInfo) => {
  test.setTimeout(300_000);
  await enterSearch(page);
  const rows = [];
  for (const budget of [100, 1000, 10000]) {
    for (const mode of ['exact', 'probability']) {
      for (const space of ['v1', 'q8']) {
        await page.locator('#search-space').selectOption(space);
        await configureSearch(page, {
          prompt: 'What is 2 + 2?', target: '4', strategy: 'random', address: '0', mode, budget, max_results: 3,
        });
        const started = Date.now();
        await searchButton(page, 'Start Search').click();
        await expect(status(page)).toHaveAttribute('data-status', 'completed', { timeout: 120_000 });
        const wallMs = Date.now() - started;
        const archive = await exportSearch(page);
        const wasmBytes = Number(await page.locator('#search-checked').getAttribute('data-wasm-bytes'));
        expect(archive.progress.checked).toBe(budget);
        expect(wasmBytes).toBeGreaterThan(0);
        rows.push({ space, mode, budget, wallMs, activeMs: archive.active_time_ms,
          modelsPerSecond: budget * 1000 / archive.active_time_ms, wasmBytes,
          exactMatches: archive.progress.exact_matches,
          addresses: archive.results.map(({ address }: { address: string }) => address) });
      }
    }
  }
  const report = { browser: browserName, version: browser.version(), mobileEmulation: isMobile,
    viewport: page.viewportSize(), rows };
  await mkdir('test-results', { recursive: true });
  await writeFile(`test-results/babel-benchmark-${testInfo.project.name}.json`, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
});
