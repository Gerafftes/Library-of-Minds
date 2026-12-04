import { expect, test } from '@playwright/test'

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
