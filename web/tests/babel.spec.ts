import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { expect, test, type Page } from '@playwright/test';
import fixture from '../../tests/fixtures/babel-reference.json' with { type: 'json' };
import { enterSearch, exportSearch, searchButton, status } from './search-support';

const byteCount = 108288;
const magic = Buffer.from('LOM-BABEL-Q8-V1\0');
const seeded = fixture.models.find((entry) => entry.kind === 'seeded')!;
const converted = fixture.models.find((entry) => entry.kind === 'converted' && entry.seed === '226')!;

function fileFor(raw: Buffer) {
  const checksum = createHash('sha256').update(magic).update(raw).digest();
  return Buffer.concat([magic, raw, checksum]);
}

async function openBabel(page: Page) {
  await page.goto('/#/babel');
  await expect(page.getByRole('heading', { name: 'Complete Babel', exact: true })).toBeVisible();
}

async function download(page: Page, id: string) {
  const waiting = page.waitForEvent('download');
  await page.locator(id).click();
  const file = await waiting;
  return readFile(await file.path());
}

test('visits, runs and exchanges a full seeded Q8 address', async ({ page }) => {
  await openBabel(page);
  await page.locator('#babel-seed').fill(seeded.seed!);
  await page.locator('#babel-seeded').click();
  const id = page.locator('#babel-model-id');
  await expect(id).toHaveText(seeded.model_id);
  await expect(page.locator('#babel-parameters')).toHaveText('108,288');
  await expect(page.locator('#babel-histogram-count')).toContainText('108,288');
  await page.locator('#babel-weight-format').selectOption('fp32');
  await expect(page.locator('#babel-matrix-row')).toBeEnabled();
  await page.locator('#babel-weight-format').selectOption('q8');
  await page.locator('#babel-next').click();
  await expect(id).not.toHaveText(seeded.model_id);
  await page.locator('#babel-previous').click();
  await expect(id).toHaveText(seeded.model_id);

  await page.locator('#babel-prompt').fill('Babel');
  await page.locator('#babel-byte-limit').fill('6');
  await page.locator('#babel-run').click();
  await expect(page.locator('#babel-run-status')).toHaveText('Complete');
  const expected = seeded.generated_bytes.map((byte) => byte.toString(16).padStart(2, '0')).join(' ');
  await expect(page.locator('#babel-raw-hex')).toHaveText(expected);
  const binary = await download(page, '#babel-export');
  const rawHex = await download(page, '#babel-export-hex');
  expect(binary.length).toBe(magic.length + byteCount + 32);
  expect(rawHex.toString().trim()).toBe(binary.subarray(magic.length, -32).toString('hex'));

  const corrupted = Buffer.from(binary);
  corrupted[magic.length] ^= 1;
  await page.locator('#babel-file').setInputFiles({ name: 'broken.babel', mimeType: 'application/octet-stream', buffer: corrupted });
  await expect(page.locator('#babel-error')).toBeVisible();
  await expect(id).toHaveText(seeded.model_id);
  await page.locator('#babel-file').setInputFiles({ name: 'roundtrip.babel', mimeType: 'application/octet-stream', buffer: binary });
  await expect(page.locator('#babel-error')).toBeHidden();
  await expect(id).toHaveText(seeded.model_id);
});

test('converts an existing v1 mind, reports weight and inference differences and fits a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 900 });
  await openBabel(page);
  await page.locator('#babel-v1-address').fill('226');
  await page.locator('#babel-convert').click();
  await expect(page.locator('#babel-model-id')).toHaveText(converted.model_id);
  await expect(page.locator('#babel-conversion-source')).toHaveText('226');
  await expect(page.locator('#babel-conversion-saturation')).toHaveText('0');
  await page.locator('#babel-prompt').fill('Babel');
  await page.locator('#babel-byte-limit').fill('6');
  await page.locator('#babel-compare').click();
  await expect(page.locator('#babel-logit-rmse')).not.toHaveText('–');
  expect(Number(await page.locator('#babel-logit-rmse').textContent())).toBeGreaterThan(0);
  await expect(page.locator('#babel-converted-output')).toBeVisible();
  expect(await page.locator('#babel-converted-output').textContent()).toMatch(/^[\da-f]{2}( [\da-f]{2}){5}$/);
  await page.locator('#babel-prompt').fill('What is 2+2?');
  await page.locator('#babel-run').click();
  const predictions = page.locator('#babel-predictions');
  await expect(predictions.locator('tbody td:first-child')).toHaveText(['4 ✓', 'y', 'E', '0xdd', 'j']);
  await expect(predictions.locator('tbody tr').first().locator('td')).toHaveText(['4 ✓', '1.341', '1.273%']);
  await expect(predictions.locator('option')).toHaveCount(6);
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  await page.locator('#babel-next').click();
  await expect(predictions).toBeHidden();
});

test('stores full Q8 hits, reopens one and round-trips the versioned Search archive', async ({ page }) => {
  const raw = Buffer.alloc(byteCount);
  raw[byteCount - 256 + 0x34] = 127;
  const modelId = createHash('sha256').update(magic).update(raw).digest('hex');
  await enterSearch(page);
  await page.locator('#search-space').selectOption('q8');
  await page.locator('#search-strategy').selectOption('sequential');
  await expect(page.locator('#search-max-results')).toHaveAttribute('max', '77');
  await page.locator('#search-babel-file').setInputFiles({
    name: 'start.babel', mimeType: 'application/octet-stream', buffer: fileFor(raw),
  });
  await expect(page.locator('#search-babel-file-status')).toHaveText('Loaded start.babel');
  await page.locator('#search-prompt').fill('What is 2+2?');
  await page.locator('#search-target').fill('4');
  await page.locator('#search-budget').fill('3');
  await page.locator('#search-max-results').fill('2');
  await searchButton(page, 'Start Search').click();
  await expect(status(page)).toHaveAttribute('data-status', 'completed');
  const archive = await exportSearch(page);
  expect(archive.schema_version).toBe(2);
  expect(archive.address_version).toBe('babel-q8-v1');
  expect(archive.progress).toMatchObject({ checked: 3, exact_matches: 3 });
  expect(archive.results).toHaveLength(2);
  expect(archive.results[0]).toMatchObject({ model_id: modelId, generated_bytes: [0x34] });
  expect(Buffer.from(archive.addresses[modelId], 'base64')).toEqual(raw);

  await page.reload();
  await page.getByRole('link', { name: `Open mind ${modelId} in Complete Babel` }).click();
  await expect(page.locator('#babel-model-id')).toHaveText(modelId);
  await page.locator('#babel-byte-limit').fill('1');
  await page.locator('#babel-run').click();
  await expect(page.locator('#babel-raw-hex')).toHaveText('34');
  await page.locator('#search-link').click();
  await page.locator('#search-file').setInputFiles({
    name: 'babel-search.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(archive)),
  });
  await expect(page.locator('#search-result-summary')).toHaveAttribute('data-source', 'imported');
  expect((await exportSearch(page)).addresses).toEqual(archive.addresses);
});
