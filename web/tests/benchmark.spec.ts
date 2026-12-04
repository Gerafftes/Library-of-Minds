import { expect, test } from '@playwright/test'
import { mkdir, writeFile } from 'node:fs/promises'

const byteCount = 128
const sampleCount = 5

test('cold model load and full-context throughput @benchmark', async ({ page, browser, browserName, isMobile }, testInfo) => {
  await page.addInitScript(() => {
    const observer = new MutationObserver(() => {
      if (!document.querySelector('#run:enabled')) return
      performance.mark('benchmark-model-ready')
      observer.disconnect()
    })
    observer.observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ['disabled'] })
  })
  await page.goto('/#/mind/v1/9223372036854775808')
  const run = page.getByRole('button', { name: 'Run Mind' })
  await expect(run).toBeEnabled()
  const coldPageAndModelMs = await page.evaluate(() => performance.getEntriesByName('benchmark-model-ready')[0].startTime)
  await page.locator('#explorer-view').getByLabel('Prompt', { exact: true }).fill('x'.repeat(128))
  await page.getByRole('slider', { name: 'Tokens to generate' }).press('End')

  const samples = []
  for (let sample = 0; sample <= sampleCount; sample++) {
    await run.click()
    await expect(page.locator('#run-status')).toHaveText('Complete')
    await expect(page.locator('#byte-count')).toHaveText(`${byteCount} bytes`)
    const milliseconds = Number(await page.locator('#duration').getAttribute('data-ms'))
    expect(milliseconds).toBeGreaterThan(0)
    if (sample > 0) {
      samples.push({ milliseconds, bytesPerSecond: byteCount * 1000 / milliseconds })
    }
  }
  const metrics = {
    project: testInfo.project.name,
    browser: browserName,
    browserVersion: browser.version(),
    mobileEmulation: isMobile,
    viewport: page.viewportSize(),
    coldPageAndModelMs,
    bytesPerSample: byteCount,
    medianBytesPerSecond: samples.map(({ bytesPerSecond }) => bytesPerSecond).sort((a, b) => a - b)[Math.floor(sampleCount / 2)],
    samples,
  }
  const report = JSON.stringify(metrics, null, 2)
  await mkdir('test-results', { recursive: true })
  await writeFile(`test-results/benchmark-${testInfo.project.name}.json`, report)
  console.log(JSON.stringify(metrics))
})
