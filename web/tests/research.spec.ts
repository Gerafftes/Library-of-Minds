import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import { execFileSync } from 'node:child_process'

test.beforeEach(async ({ page }) => {
  await page.goto('./#/research')
  await expect(page.getByRole('heading', { name: 'Research Lab', exact: true })).toBeVisible()
})
test('raw benchmark, tensor profile and signed changes', async ({ page }) => {
  await page.locator('#lab-family').selectOption('all')
  await page.locator('#lab-evaluate').click()
  await expect(page.locator('#lab-profile tbody tr')).toHaveCount(8)
  await page.getByText('Prompts, targets and raw greedy bytes').click()
  await expect(page.locator('#lab-profile details table')).toBeVisible()
  await page.getByRole('button', { name: 'Weight Lab', exact: true }).click()
  await page.locator('#lab-inspect').click()
  await expect(page.locator('#lab-tensor option')).toHaveCount(35)
  await page.locator('#lab-tensor').selectOption('byte_head.weight')
  await page.locator('#lab-mutation').selectOption('single')
  await page.locator('#lab-mutate').click()
  await expect(page.locator('#lab-change-count')).toContainText('1 changed')
  await expect(page.locator('#lab-weight-result tbody tr')).toHaveCount(2)
})
test('frozen winner survives reload, export, import and replay', async ({ page }, info) => {
  await page.getByRole('button', { name: 'Evolution Lab', exact: true }).click()
  await page.locator('#lab-calls').fill('32')
  await page.locator('#lab-population').fill('8')
  await page.locator('#lab-parents').fill('2')
  await page.locator('#lab-elites').fill('1')
  await page.locator('#lab-start').click()
  await expect(page.locator('#lab-status')).toContainText('Search frozen')
  await page.locator('#lab-test').click()
  await expect(page.locator('#lab-assessment')).toContainText('Independently tested')
  const download = page.waitForEvent('download')
  await page.locator('#lab-export').click()
  const file = await (await download).path()
  const bytes = await readFile(file!)
  const archive = JSON.parse(bytes.toString())
  expect(archive.work.inference_calls).toBe(32)
  expect(archive.records).toHaveLength(16)
  expect(archive.winner_hex).toHaveLength(216576)
  console.log('Research browser pilot', info.project.name, JSON.stringify(archive.work))
  await page.reload()
  await page.getByRole('button', { name: 'Evolution Lab', exact: true }).click()
  await page.locator('#lab-saved').selectOption({ index: 1 })
  await expect(page.locator('#lab-assessment')).toContainText('Independently tested')
  await page
    .locator('#lab-import')
    .setInputFiles({ name: 'research.json', mimeType: 'application/json', buffer: bytes })
  await expect(page.locator('#lab-result')).toContainText('Imported · unverified')
  await expect(page.locator('#lab-test')).toBeDisabled()
  await page.locator('#lab-replay').click()
  await expect(page.locator('#lab-status')).toContainText('Replay matched')
  await page.locator('#lab-test').click()
  await expect(page.locator('#lab-assessment')).toContainText('Exploratory retest')
  await page.locator('#lab-open').click()
  await expect(page.locator('#babel-model-id')).toHaveText(archive.records[archive.winner].id)
})
test('pause freezes work and stop preserves a partial population', async ({ page }) => {
  await page.getByRole('button', { name: 'Evolution Lab', exact: true }).click()
  await page.locator('#lab-calls').fill('100000')
  await page.locator('#lab-generations').fill('10000')
  await page.locator('#lab-patience').fill('0')
  await page.locator('#lab-rounds').fill('8')
  await page.locator('#lab-start').click()
  await expect(page.locator('#lab-progress')).toContainText('models')
  await page.locator('#lab-pause').click()
  await expect(page.locator('#lab-status')).toContainText('Paused')
  const frozen = await page.locator('#lab-progress').innerText()
  await page.getByRole('button', { name: 'Benchmark Lab', exact: true }).click()
  await page.getByRole('button', { name: 'Evolution Lab', exact: true }).click()
  await expect(page.locator('#lab-progress')).toHaveText(frozen)
  await page.locator('#lab-resume').click()
  await expect(page.locator('#lab-stop')).toBeEnabled()
  await page.locator('#lab-stop').click()
  await expect(page.locator('#lab-status')).toContainText('Search frozen · User')
})
test('comparison freezes all equal-budget trials before assessments', async ({ page }) => {
  await page.getByRole('button', { name: 'Experiment Lab', exact: true }).click()
  await page.locator('#lab-seeds').fill('7,73')
  await page.locator('#lab-calls').fill('20')
  await page.locator('#lab-compare').click()
  await expect(page.locator('#lab-status')).toContainText('Comparison complete', { timeout: 30000 })
  const rows = page.locator('#lab-comparison tbody tr')
  await expect(rows).toHaveCount(8)
  for (const row of await rows.all()) {
    await expect(row.locator('td').nth(3)).toHaveText('20')
    await expect(row.locator('td').last()).toContainText('%')
  }
})

test('validates numeric fields and preserves manual ancestry in a search archive', async ({ page }) => {
  await page.locator('#lab-suite-seed').fill('4294967296')
  await page.locator('#lab-evaluate').click()
  await expect(page.locator('#lab-error')).toContainText('Task seed')
  await page.locator('#lab-suite-seed').fill('31')
  await page.getByRole('button', { name: 'Weight Lab', exact: true }).click()
  await page.locator('#lab-mutation').selectOption('single')
  await page.locator('#lab-mutate').click()
  await expect(page.locator('#lab-status')).toContainText('lineage saved')
  await page.locator('#lab-mutation-seed').fill('18')
  await page.locator('#lab-mutate').click()
  await expect(page.locator('#lab-trail')).toContainText('2 mutations')
  const download = page.waitForEvent('download')
  await page.locator('#lab-export-lineage').click()
  const file = await (await download).path()
  await page.reload()
  await page.getByRole('button', { name: 'Weight Lab', exact: true }).click()
  await page.locator('#lab-import-lineage').setInputFiles(file!)
  await expect(page.locator('#lab-trail')).toContainText('2 mutations')
  await page.getByRole('button', { name: 'Evolution Lab', exact: true }).click()
  await page.locator('#lab-start-source').selectOption('selected_model')
  await page.locator('#lab-calls').fill('4')
  await page.locator('#lab-start').click()
  await expect(page.locator('#lab-status')).toContainText('Search frozen')
  const archiveDownload = page.waitForEvent('download')
  await page.locator('#lab-export').click()
  const archive = JSON.parse(await readFile((await (await archiveDownload).path())!, 'utf8'))
  expect(archive.input_lineages[0].lineage.edges).toHaveLength(2)
  expect(archive.input_lineages[0].lineage.edges[1].model_id).toBe(archive.records[0].id)
  await page.locator('#lab-cohort').click()
  await expect(page.locator('#lab-associations')).toContainText('Discovery associations')
})

test('can stop testing the frozen comparison finalists', async ({ page }) => {
  await page.getByRole('button', { name: 'Experiment Lab', exact: true }).click()
  await page.locator('#lab-family').selectOption('copy')
  await page.locator('#lab-seeds').fill('7,73')
  await page.locator('#lab-calls').fill('64')
  await page.locator('#lab-compare').click()
  await expect(page.locator('#lab-status')).toContainText('Testing frozen finalists', { timeout: 30000 })
  await page.locator('#lab-stop').click()
  await expect(page.locator('#lab-status')).toContainText('Comparison testing stopped', { timeout: 30000 })
  await expect(page.locator('#lab-saved option')).toHaveCount(9)
})

test('remembers held-out exposure from a version-one research database', async ({ page, browser }) => {
  const legacy = await browser.newPage()
  try {
    await legacy.goto(new URL('./', page.url()).href)
    await legacy.evaluate(
      () =>
        new Promise<void>((resolve, reject) => {
          const r = indexedDB.open('library-of-minds-research', 1)
          r.onupgradeneeded = () => {
            r.result.createObjectStore('headers', { keyPath: 'id' })
            r.result.createObjectStore('archives')
          }
          r.onsuccess = () => {
            const tx = r.result.transaction('archives', 'readwrite')
            tx.objectStore('archives').put(
              JSON.stringify({
                generator_version: 'balanced-byte-tasks-v1',
                config: { family: 'character' },
                assessment: { confirmed: false },
              }),
              'prior'
            )
            tx.oncomplete = () => {
              r.result.close()
              resolve()
            }
            tx.onabort = () => reject(tx.error)
          }
        })
    )
    await legacy.getByRole('link', { name: 'Research Lab' }).click()
    await legacy.getByRole('button', { name: 'Evolution Lab', exact: true }).click()
    await legacy.locator('#lab-calls').fill('4')
    await legacy.locator('#lab-start').click()
    await expect(legacy.locator('#lab-status')).toContainText('Search frozen')
    await legacy.locator('#lab-test').click()
    await expect(legacy.locator('#lab-status')).toContainText('Exploratory retest complete')
  } finally {
    await legacy.close()
  }
})

test('guided search combines task families and assesses an exported frozen winner', async ({ page }) => {
  await page.getByRole('button', { name: 'Guided Search', exact: true }).click()
  await page.getByRole('checkbox', { name: 'Logic', exact: true }).check()
  await page.locator('#lab-guided-rounds').fill('2')
  await page.locator('#lab-calls').fill('84')
  await page.locator('#lab-fitness').selectOption('balanced')
  await page.locator('#lab-guided-start').click()
  await expect(page.locator('#lab-status')).toContainText('Guided search frozen')
  await expect(page.locator('#lab-result')).toContainText('Benchmark V2 discovery')
  await page.locator('#lab-test').click()
  await expect(page.locator('#lab-assessment')).toContainText('Extrapolation')
  await expect(page.locator('#lab-assessment tbody tr')).toHaveCount(6)
  const download = page.waitForEvent('download')
  await page.locator('#lab-export').click()
  const file = await (await download).path()
  await page.locator('#lab-import').setInputFiles(file!)
  await expect(page.locator('#lab-result')).toContainText('Imported · unverified')
  await page.locator('#lab-open').click()
  await expect(page.locator('#babel-model-id')).toHaveText(/^[0-9a-f]{64}$/)
})

test('sensitivity lab compares a controlled intervention and opens its child', async ({ page }) => {
  await page.getByRole('button', { name: 'Sensitivity Lab' }).click()
  await page.locator('#lab-sensitivity-scope').selectOption('attention')
  await page.locator('#lab-sensitivity-operation').selectOption('coordinate')
  await page.locator('#lab-sensitivity-run').click()
  await expect(page.locator('#lab-sensitivity-result')).toContainText('Changed Q8 weights 1')
  await expect(page.locator('#lab-sensitivity-result tbody tr')).toHaveCount(2)
  await page.locator('#lab-sensitivity-open').click()
  await expect(page.locator('#babel-model-id')).toHaveText(/^[0-9a-f]{64}$/)
})

test('reference checkpoints keep trained provenance through quantization and guided search', async ({ page }) => {
  const checkpoint = execFileSync('python3', ['-c',
    'from zipfile import ZipFile; import sys; sys.stdout.buffer.write(ZipFile(sys.argv[1]).read("reference/character.safetensors"))',
    '../docs/results/phase6-guided-discovery.zip'])
  await page.getByRole('button', { name: 'Reference Lab' }).click()
  await page.locator('#lab-reference-file').setInputFiles({
    name: 'character.safetensors', mimeType: 'application/octet-stream', buffer: checkpoint,
  })
  await page.locator('#lab-reference-compare').click()
  await expect(page.locator('#lab-reference-result')).toContainText('Trained · Character')
  await expect(page.locator('#lab-reference-result tbody')).toContainText('FP32')
  await expect(page.locator('#lab-reference-result tbody')).toContainText('Q8')
  await page.getByRole('button', { name: 'Guided Search', exact: true }).click()
  await page.locator('#lab-guided-method').selectOption('reference_guided')
  await page.locator('#lab-guided-rounds').fill('1')
  await page.locator('#lab-calls').fill('4')
  await page.locator('#lab-guided-start').click()
  await expect(page.locator('#lab-result')).toContainText('Reference-guided · trained root')
})
