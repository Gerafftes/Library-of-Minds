import { expect, test } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import { checkedCount, configureSearch, enterSearch, exportSearch, searchButton, status } from '../tests/search-support';

const workloads = [[100, 12, 1], [1000, 32, 4], [10000, 64, 8]];
const extend = (source: string, count: number) => source.repeat(Math.ceil(count / source.length)).slice(0, count);

test('benchmarks production search and stop responsiveness @benchmark', async ({ page, browser, browserName, isMobile }, testInfo) => {
  test.setTimeout(300_000);
  await enterSearch(page);
  const rows = [];
  for (const [budget, promptBytes, targetBytes] of workloads) {
    for (const mode of ['exact', 'probability']) {
      await configureSearch(page, {
        prompt: extend('What is 2+2? In the library of minds, the next answer is ', promptBytes),
        target: extend('4 this is the expected answer', targetBytes),
        strategy: 'sequential', address: '0', mode, budget, max_results: 3,
      });
      const started = Date.now();
      await searchButton(page, 'Start Search').click();
      await expect(status(page)).toHaveAttribute('data-status', 'completed', { timeout: 180_000 });
      const wallMs = Date.now() - started;
      const wasmBytes = Number(await page.locator('#search-checked').getAttribute('data-wasm-bytes'));
      const archive = await exportSearch(page);
      expect(archive.progress.checked).toBe(budget);
      expect(wasmBytes).toBeGreaterThan(0);
      rows.push({ budget, promptBytes, targetBytes, mode, wallMs, activeMs: archive.active_time_ms,
        modelsPerSecond: budget * 1000 / archive.active_time_ms, wasmBytes,
        addresses: archive.results.map(({ address }: { address: string }) => address) });
    }
  }
  const stopLatencyMs = [];
  for (let sample = 0; sample < 5; sample += 1) {
    await configureSearch(page, { prompt: 'x'.repeat(128), target: '4 bytes!', strategy: 'sequential',
      address: '0', mode: 'probability', budget: 100_000, max_results: 3 });
    await searchButton(page, 'Start Search').click();
    await expect.poll(() => checkedCount(page)).toBeGreaterThan(0);
    stopLatencyMs.push(await page.evaluate(() => new Promise<number>((resolve) => {
      const status = document.getElementById('search-status')!;
      const button = [...document.querySelectorAll<HTMLButtonElement>('button')].find((candidate) => candidate.textContent?.trim() === 'Stop Search')!;
      const started = performance.now();
      const observer = new MutationObserver(() => {
        if (status.dataset.status === 'stopped') {
          observer.disconnect();
          resolve(performance.now() - started);
        }
      });
      observer.observe(status, { attributes: true, attributeFilter: ['data-status'] });
      button.click();
    })));
  }
  const report = { browser: browserName, browserVersion: browser.version(), mobileEmulation: isMobile,
    viewport: page.viewportSize(), rows, stopLatencyMs };
  await mkdir('test-results', { recursive: true });
  await writeFile(`test-results/search-benchmark-${testInfo.project.name}.json`, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
});
