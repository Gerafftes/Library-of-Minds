import { readFileSync } from 'node:fs'
import { expect, test } from '@playwright/test'

test('ships the project license and upstream notices with the app', async ({ page }) => {
  await page.goto('./#/info')
  const link = page.getByRole('link', { name: 'Licenses and third-party notices' })
  await expect(link).toHaveAttribute('href', './third-party-notices.txt')
  const response = await page.request.get('./third-party-notices.txt')
  expect(response.ok()).toBe(true)
  const notices = await response.text()
  for (const path of [
    '../NOTICE', '../LICENSE', '../THIRD_PARTY_NOTICES.md', '../crates/mind-engine/src/rng/NOTICES.md',
    'src/vendor/ha-mr/LICENSE', 'src/fonts/source-sans.OFL.txt', 'src/fonts/source-code-pro.OFL.txt',
  ]) {
    expect(notices).toContain(readFileSync(path, 'utf8').trim())
  }
})

test('opens model 226 from the guide and reproduces both one-byte answers', async ({ page }) => {
  await page.goto('./#/info')
  await page.getByRole('link', { name: 'Open model 226' }).click()
  await expect(page.locator('#address')).toHaveValue('226')
  await expect(page.locator('#run')).toBeEnabled()
  await page.locator('#byte-limit').press('Home')
  await page.locator('#valid-utf8').uncheck()
  for (const [prompt, answer] of [['What is 2+2?', '4'], ['What is 2+1?', 'j']]) {
    await page.locator('#prompt').fill(prompt)
    await page.locator('#run').click()
    await expect(page.locator('#decoded')).toHaveText(answer)
  }
})

test('opens contextual help, answers a FAQ and returns to the selected mind', async ({ page }) => {
  await page.goto('./#/mind/v1/7')
  await expect(page.locator('#run')).toBeEnabled()
  await page.locator('#prompt').fill('Remember this prompt')
  await page.getByRole('link', { name: 'Reading the output' }).click()
  await expect(page.locator('#info-output')).toBeFocused()
  await expect(page.locator('#info-link')).toHaveAttribute('aria-current', 'page')
  await expect(page.locator('#explorer-view')).toBeHidden()

  const question = page.getByText('How can I reproduce an answer?', { exact: true })
  await question.focus()
  await question.press('Enter')
  await expect(page.locator('#info-view details[open] p')).toContainText('same model address')
  await page.goBack()
  await expect(page.locator('#address')).toHaveValue('7')
  await expect(page.locator('#prompt')).toHaveValue('Remember this prompt')
})

test('loads guide links directly and fits a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 })
  await page.goto('./#/info/research')
  await expect(page.locator('#info-research')).toBeFocused()
  await page.getByRole('link', { name: 'Info & FAQ' }).click()
  await expect(page).toHaveURL(/#\/info$/)
  const skip = page.getByRole('link', { name: 'Skip to guide' })
  await skip.focus()
  await skip.press('Enter')
  await expect(page.locator('#info-heading')).toBeFocused()
  await page.getByRole('link', { name: 'Jump to the FAQ' }).click()
  await expect(page.locator('#info-faq')).toBeFocused()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320)
})
