import { expect, type Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';

export const status = (page: Page) => page.locator('#search-status');
export const checked = (page: Page) => page.locator('#search-checked');
export const searchButton = (page: Page, name: string) => page.getByRole('button', { name, exact: true });

export async function enterSearch(page: Page) {
  await page.goto('/');
  await page.getByRole('link', { name: 'Search', exact: true }).click();
  await expect(page).toHaveURL(/#\/search$/);
  await expect(page.getByRole('heading', { name: 'Search', exact: true })).toBeVisible();
}

export async function configureSearch(page: Page, inputs: {
  prompt: string; target: string; strategy: string; mode: string;
  budget: number; address: string; max_results: number; timeLimitSeconds?: number;
}) {
  await page.locator('#search-prompt').fill(inputs.prompt);
  await page.locator('#search-target').fill(inputs.target);
  await page.locator('#search-strategy').selectOption(inputs.strategy);
  await page.locator('#search-mode').selectOption(inputs.mode);
  await page.locator('#search-address').fill(inputs.address);
  await page.locator('#search-budget').fill(String(inputs.budget));
  await page.locator('#search-time-limit').fill(inputs.timeLimitSeconds?.toString() ?? '');
  await page.locator('#search-max-results').fill(String(inputs.max_results));
}

export async function exportSearch(page: Page) {
  const pending = page.waitForEvent('download');
  await searchButton(page, 'Export Results').click();
  const download = await pending;
  expect(download.suggestedFilename()).toMatch(/\.json$/);
  const payload = await readFile(await download.path(), 'utf8');
  return JSON.parse(payload);
}

export async function checkedCount(page: Page) {
  return Number((await checked(page).textContent())?.replace(/[^\d]/g, ''));
}
