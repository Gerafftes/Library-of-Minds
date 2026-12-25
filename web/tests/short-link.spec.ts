import { expect, test } from '@playwright/test'

// Serve the production build at the Pages origin without calling the public site.
test('shares the selected public mind and study using ha.mr', async ({ page }) => {
  const site = 'https://gerafftes.github.io/Library-of-Minds/'
  await page.route(site + '**', async route => {
    const path = route.request().url().slice(site.length)
    const response = await page.request.get('http://127.0.0.1:4173/' + path)
    await route.fulfill({ response })
  })
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: async () => { throw new Error('Use copy dialog') } },
    })
  })
  await page.goto(site + '#/mind/v1/0')
  await page.locator('#share').click()
  // Produced by the upstream standalone.js ASCII encoder.
  await expect(page.locator('#share-url')).toHaveValue("https://ha.mr/#2(pDwtqF6WC~5h1D'g60oF;7Ax8xz5-njLcU9")
  await page.getByRole('button', { name: 'Close', exact: true }).click()
  await page.getByRole('link', { name: 'Research Lab', exact: true }).click()
  await page.getByRole('button', { name: 'Experiment Lab', exact: true }).click()
  const study = page.getByRole('link', { name: 'Published measurements and experiment archives' })
  await expect(study).toHaveAttribute('href', /^https:\/\/ha\.mr\/#/)
  expect((await study.getAttribute('href'))!.length).toBe(75)
  await page.unrouteAll({ behavior: 'wait' })
})
