import { expect, test } from '@playwright/test';
import fixture from '../../tests/fixtures/search-reference.json' with { type: 'json' };
import { checkedCount, configureSearch, enterSearch, exportSearch, searchButton, status } from './search-support';

const exact = fixture.cases.find((entry) => entry.name === 'exact-four')!;
const probability = fixture.cases.find((entry) => entry.name === 'random-empty-prompt')!;

test('finds a real exact answer, persists it and opens the same model', async ({ page }) => {
  await enterSearch(page);
  await configureSearch(page, exact.config);
  await searchButton(page, 'Start Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'completed');
  const archive = await exportSearch(page);
  expect(archive.address_version).toBe('v1');
  expect(archive.strategy_version).toBe('sequential-u64-v1');
  expect(archive.config).toMatchObject(exact.config);
  expect(archive.progress).toMatchObject({ checked: 8, remaining: 0, exact_matches: 1 });
  expect(archive.inference).toMatchObject({ decoding: 'greedy', valid_utf8: false, context_bytes: 128, target_bytes: 1 });
  expect(archive.results).toHaveLength(1);
  expect(archive.results[0]).toMatchObject(exact.candidates.find(({ exact_match }) => exact_match)!);
  expect(archive.results[0].duration_ms).toBeGreaterThanOrEqual(0);

  await expect(searchButton(page, 'Start Search')).toBeEnabled();
  await page.reload();
  const found = page.getByRole('link', { name: /Open mind.*226/i });
  await expect(found).toBeVisible();
  await found.click();
  await expect(page).toHaveURL(/#\/mind\/v1\/226$/);
  await expect(page.locator('#weight-hash')).toHaveText(archive.results[0].weight_hash);
  await page.locator('#explorer-view').getByLabel('Prompt', { exact: true }).fill(exact.config.prompt);
  await page.getByRole('slider', { name: 'Tokens to generate' }).press('Home');
  await page.locator('#run').click();
  await expect(page.locator('#run-status')).toHaveText('Complete');
  await expect(page.locator('#raw-hex')).toHaveText('34');
});

test('ranks high-seed probability candidates and round-trips the JSON archive', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 900 });
  await enterSearch(page);
  await configureSearch(page, probability.config);
  await searchButton(page, 'Start Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'completed');
  const archive = await exportSearch(page);
  const expected = [...probability.candidates]
    .sort((a, b) => b.mean_log_probability! - a.mean_log_probability!)
    .slice(0, probability.config.max_results);
  expect(archive.config.address).toBe(probability.config.address);
  expect(archive.strategy_version).toBe('splitmix64-permutation-v1');
  expect(archive.progress).toMatchObject({ checked: 6, remaining: 0, exact_matches: 0 });
  expect(archive.results.map(({ address }: { address: string }) => address)).toEqual(expected.map(({ address }) => address));
  for (const [index, result] of archive.results.entries()) {
    expect(result.exact_match).toBe(false);
    expect(result.generated_bytes).toEqual(expected[index].generated_bytes);
    expect(result.mean_log_probability).toBeCloseTo(expected[index].mean_log_probability!, 4);
  }
  await page.locator('#search-file').setInputFiles({
    name: 'search-results.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(archive)),
  });
  await expect(page.locator('#search-result-summary')).toHaveAttribute('data-source', 'imported');
  await expect(page.getByRole('link', { name: new RegExp(`Open mind.*${expected[0].address}`, 'i') })).toBeVisible();
  const imported = await exportSearch(page);
  expect(imported.results).toEqual(archive.results);
  expect(imported.source).toBe('imported');
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
});

test('pauses, resumes, and stops a worker run below its model budget', async ({ page }) => {
  await enterSearch(page);
  await configureSearch(page, { ...exact.config, prompt: 'x'.repeat(128), budget: 10_000 });
  await searchButton(page, 'Start Search').click();
  await expect.poll(() => checkedCount(page)).toBeGreaterThan(0);
  await searchButton(page, 'Pause Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'paused');
  const pauseCount = await checkedCount(page);
  await page.waitForTimeout(150);
  expect(await checkedCount(page)).toBe(pauseCount);
  await searchButton(page, 'Resume Search').click();
  await expect.poll(() => checkedCount(page)).toBeGreaterThan(pauseCount);
  await searchButton(page, 'Stop Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'stopped');
  const archive = await exportSearch(page);
  expect(archive.progress.checked).toBeLessThan(10_000);
  expect(archive.progress.checked + archive.progress.remaining).toBe(10_000);
});

test('adapts the running ETA to a slower and then faster search rate', async ({ page }) => {
  await page.context().route('**/assets/search-worker-*.js', (route) => route.fulfill({
    contentType: 'text/javascript',
    body: `
      self.addEventListener('message', ({ data }) => {
        function report(checked, activeTimeMs, status = 'running') {
          self.postMessage({id: data.id, active_time_ms: activeTimeMs, stop_reason: null,
            progress: {status, checked, remaining: 2000 - checked, exact_matches: 0, best_score: null}});
        }
        if (data.type === 'start') {
          report(100, 1000);
          report(400, 4000);
          report(550, 7000);
        } else if (data.type === 'pause') {
          report(550, 7000, 'paused');
        } else if (data.type === 'resume') {
          report(1000, 10000);
        } else if (data.type === 'stop') {
          report(1000, 10000, 'stopped');
        }
      });
    `,
  }));

  await enterSearch(page);
  await configureSearch(page, { ...exact.config, budget: 2000 });
  const eta = page.locator('#search-eta');
  await searchButton(page, 'Start Search').click();
  await expect(eta).toHaveText('29.0 s');
  await searchButton(page, 'Pause Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'paused');
  await expect(eta).toHaveText('29.0 s');
  await searchButton(page, 'Resume Search').click();
  await expect(eta).toHaveText('6.7 s');
  await searchButton(page, 'Stop Search').click();
  await expect(eta).toHaveText('–');
});

test('stops at the active time limit and rejects an invalid archive', async ({ page }) => {
  await enterSearch(page);
  await configureSearch(page, {
    ...exact.config, prompt: 'x'.repeat(128), budget: 100_000, timeLimitSeconds: 1,
  });
  await searchButton(page, 'Start Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'stopped', { timeout: 10_000 });
  const archive = await exportSearch(page);
  expect(archive.config.time_limit_ms).toBe(1000);
  expect(archive.stop_reason).toBe('time-limit');
  expect(archive.active_time_ms).toBeGreaterThanOrEqual(1000);
  expect(archive.active_time_ms).toBeLessThan(1600);
  expect(archive.progress.checked).toBeLessThan(100_000);

  await page.locator('#search-file').setInputFiles({
    name: 'invalid.json', mimeType: 'application/json', buffer: Buffer.from('{"schema_version":1}'),
  });
  await expect(page.locator('#search-import-error')).toBeVisible();
  expect(await checkedCount(page)).toBe(archive.progress.checked);
});
