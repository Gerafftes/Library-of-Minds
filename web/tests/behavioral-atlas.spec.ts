import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

test.beforeEach(async ({ page }) => {
  await page.goto('./#/research')
  await page.getByRole('button', { name: 'Behavioral Atlas', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Atlas Explorer' })).toBeVisible()
})

test('loads Q8 files into a map and restores the elite in Complete Babel', async ({ page }) => {
  await page.getByText('Population maps and saved experiments').click()
  await page.getByLabel('Group for Q8 files').selectOption('seeded_random')
  await page.getByLabel('Map Q8 files').setInputFiles({
    name: 'zero.hex', mimeType: 'text/plain', buffer: Buffer.from('00'.repeat(108_288)),
  })
  await expect(page.locator('#atlas-status')).toContainText('48 / 48 logical logits')
  const cell = page.locator('#atlas-grid button[aria-pressed=true]')
  await expect(cell).toHaveAttribute('aria-label', /1 candidates, 0.0% best quality/)
  await expect(page.locator('#atlas-model')).toContainText('Constant output')
  await expect(page.locator('#atlas-model')).toContainText('Input insensitive')
  await page.getByText('Greedy outputs (48)').click()
  await expect(page.locator('#atlas-model table').last()).toContainText('0x00')
  await cell.press('ArrowRight')
  await expect(page.locator('#atlas-selection')).toContainText('Empty cell')
  await page.locator('#atlas-grid button[data-cell="0"]').click()
  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download Q8 address' }).click()
  const file = await (await download).path()
  expect(await readFile(file!, 'utf8')).toBe('00'.repeat(108_288))
  await page.getByRole('button', { name: 'Open elite in Complete Babel' }).click()
  await expect(page).toHaveURL(/#\/babel/)
  await expect(page.getByRole('heading', { name: 'Complete Babel', exact: true })).toBeVisible()
})

test('pauses, exports and resumes an atlas checkpoint after reload', async ({ page }) => {
  await page.locator('#atlas-budget').fill('24000')
  await page.getByRole('button', { name: 'Start search', exact: true }).click()
  await page.waitForFunction(() => Number(document.querySelector<HTMLProgressElement>('#atlas-progress')?.value) >= 48)
  await page.getByRole('button', { name: 'Pause', exact: true }).click()
  await expect(page.locator('#atlas-status')).toContainText('Paused')
  await page.getByText('Population maps and saved experiments').click()
  const downloaded = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export archive', exact: true }).click()
  const text = await readFile((await (await downloaded).path())!)
  const preserved = JSON.parse(text.toString())
  expect(preserved.search.config.method).toBe('map_elites')
  expect(preserved.atlas.work.logical_calls).toBeGreaterThanOrEqual(48)
  await page.reload()
  await page.getByRole('button', { name: 'Behavioral Atlas', exact: true }).click()
  await page.getByText('Population maps and saved experiments').click()
  await page.getByLabel('Search method filter').selectOption('map_elites')
  await expect(page.locator('#atlas-saved option')).toHaveCount(2)
  await page.getByLabel('Saved atlas').selectOption({ index: 1 })
  await page.getByRole('button', { name: 'Open saved atlas' }).click()
  await expect(page.locator('#atlas-status')).toContainText('Paused')
  await page.getByLabel('Import archive').setInputFiles({ name: 'checkpoint.json', mimeType: 'application/json', buffer: text })
  await expect(page.locator('#atlas-saved option')).toHaveCount(3)
  await page.getByRole('button', { name: 'Resume', exact: true }).click()
  await page.waitForFunction(
    calls => Number(document.querySelector<HTMLProgressElement>('#atlas-progress')?.value) > calls,
    preserved.atlas.work.logical_calls,
  )
  await page.getByRole('button', { name: 'Stop', exact: true }).click()
  await expect(page.locator('#atlas-status')).toContainText('Stopped')
})

test('compares the three methods at matched logical budgets', async ({ page }) => {
  await page.locator('#atlas-budget').fill('205')
  await page.getByLabel('Initial population').fill('3')
  await page.getByLabel('Mutation scope').selectOption('output_only')
  await page.getByRole('button', { name: 'Compare all three' }).click()
  const comparison = page.locator('#atlas-comparison tbody')
  await expect(comparison.locator('tr')).toHaveCount(3)
  for (const method of ['MAP-Elites', 'Random Search', 'Standard Evolution']) {
    await expect(comparison.getByRole('row', { name: new RegExp(method) })).toContainText('192')
  }
  await expect(page.locator('#atlas-work')).toContainText('48 Transformer calls')
  await expect(page.locator('#atlas-status')).toContainText('requested 205')
})
