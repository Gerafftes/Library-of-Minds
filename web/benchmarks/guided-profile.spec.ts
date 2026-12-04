import { expect, test } from '@playwright/test'
import { mkdir, readdir, writeFile } from 'node:fs/promises'

const config = {
  method: 'random',
  distribution: 'uniform',
  benchmark_seed: 6301,
  rounds: 8,
  max_calls: 4096,
  guided: { families: ['character'], fitness: 'likelihood', constant_penalty: 0 },
}

test('profiles production WASM and independent worker throughput @benchmark', async ({ page, browser }) => {
  const wasmWorker = (await readdir('dist/assets')).find((file) => file.startsWith('research-worker-'))
  expect(wasmWorker).toBeTruthy()
  await page.goto('./')
  const rows = await page.evaluate(async ({ config, script }) => {
    const results = []
    const seeds = [7, 73]
    const run = (worker: Worker, seed: number) => new Promise<{
      id: string; score: number; active_ms: number; calls: number; bytes: number; answer: number[][]
    }>((resolve, reject) => {
      worker.onerror = (error) => reject(new Error(error.message))
      worker.onmessage = ({ data }) => {
        if (data.op === 'error') reject(new Error(data.value))
        if (data.op !== 'finished') return
        const archive = JSON.parse(data.value)
        resolve({
          id: archive.records[archive.winner].id, score: archive.discovery.mean_log_probability,
          active_ms: archive.work.elapsed_ms, calls: archive.work.inference_calls,
          bytes: archive.work.peak_accounted_bytes, answer: archive.discovery.examples.map((e: { generated: number[] }) => e.generated),
        })
      }
      worker.postMessage({ op: 'start', config: { ...config, seed }, starts: new Uint8Array(), runtime: 'profile' })
    })
    for (let repeat = 0; repeat < 3; repeat++) {
      for (const workers of repeat % 2 ? [2, 1] : [1, 2]) {
        const started = performance.now()
        const pool = Array.from({ length: workers }, () => new Worker(script, { type: 'module' }))
        try {
          const cases = workers === 1
            ? [await run(pool[0], seeds[0]), await run(pool[0], seeds[1])]
            : await Promise.all(seeds.map((seed, index) => run(pool[index], seed)))
          results.push({ workers, repeat, wall_ms: performance.now() - started, seeds, cases })
        } finally {
          pool.forEach((worker) => worker.terminate())
        }
      }
    }
    return results
  }, { config, script: './assets/' + wasmWorker })
  for (const row of rows) {
    expect(row.cases.map((c) => c.calls)).toEqual([config.max_calls, config.max_calls])
    expect(row.cases.map((c) => [c.id, c.score, c.answer])).toEqual(rows[0].cases.map((c) => [c.id, c.score, c.answer]))
  }
  const variant = process.env.MIND_PROFILE_VARIANT ?? 'standard'
  await mkdir('test-results', { recursive: true })
  await writeFile(`test-results/guided-profile-${variant}.json`,
    JSON.stringify({ variant, browser: browser.version(), config, rows }, null, 2) + '\n')
  console.log(variant, rows.map(({ workers, wall_ms }) => [workers, Math.round(wall_ms)]))
})
