import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { initSync, WasmBehaviorRun } from '../web/src/wasm/mind_engine.js'

initSync({ module: readFileSync(new URL('../web/src/wasm/mind_engine_bg.wasm', import.meta.url)) })
let cases = 0
for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  const { suite, config, expected } = JSON.parse(line)
  const limits = expected.atlas.limits
  const run = new WasmBehaviorRun(JSON.stringify(suite), JSON.stringify(config),
    expected.atlas.logit_budget, JSON.stringify(limits))
  while (run.step()) {}
  const checkpoint = run.checkpoint()
  const actual = JSON.parse(checkpoint)
  actual.atlas.work.duration_micros = 0
  assert.deepEqual(actual, expected)
  run.free()
  const restored = WasmBehaviorRun.restore(checkpoint)
  try {
    assert.equal(restored.checkpoint(), checkpoint)
    for (const cell of Object.values(expected.atlas.cells)) {
      const expectedModel = expected.atlas.models[cell.elite_id]
      const inspection = JSON.parse(restored.inspect(cell.elite_id))
      assert.deepEqual(inspection.profile, expectedModel.profile)
      assert.equal(Buffer.from(restored.address(cell.elite_id)).toString('hex'), expectedModel.address)
    }
  } finally { restored.free() }
  cases++
}
assert.equal(cases, 18)
console.log(`Native/WASM Phase 7.3 parity for ${cases} paired benchmark, scope and method cases.`)
