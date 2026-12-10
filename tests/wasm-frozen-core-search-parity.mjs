import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { initSync, WasmExperiment, WasmResearchRun, researchFrozenMask, researchRestoreLineage } from '../web/src/wasm/mind_engine.js'

initSync({ module: readFileSync(new URL('../web/src/wasm/mind_engine_bg.wasm', import.meta.url)) })
const cases = JSON.parse(readFileSync(0, 'utf8'))
assert.equal(cases.length, 12)

for (const native of cases) {
  const { config, frozen_core: evidence } = native
  const mask = JSON.parse(researchFrozenMask(JSON.stringify(config.frozen_core.scope)))
  assert.deepEqual(mask, evidence.mask)
  const original = new WasmResearchRun(JSON.stringify(config), new Uint8Array())
  for (let i = 0; i < 4; i++) original.step(0)
  const checkpoint = original.checkpoint(11)
  original.free()
  const search = WasmResearchRun.resumeCheckpoint(checkpoint)
  assert.equal(search.activeMilliseconds(), 11)
  while (!JSON.parse(search.step(11)).stop_reason) {}
  const archive = search.finish('wasm parity', 11)
  try {
    const actual = JSON.parse(archive.json())
    assert.deepEqual(actual.records, native.records)
    assert.deepEqual(actual.history, native.history)
    assert.deepEqual(actual.work.frozen_core, native.work.frozen_core)
    assert.equal(actual.work.guided.resumed_calls, 192)
    assert.equal(actual.winner_hex, native.winner_hex)
    assert.deepEqual(actual.frozen_core.frozen_before, evidence.frozen_before)
    assert.deepEqual(actual.frozen_core.frozen_after, evidence.frozen_after)
    const report = JSON.parse(archive.assessFrozenCore(7281, 2, 7, false))
    assert.deepEqual(report, evidence.assessment)
    const revived = WasmExperiment.fromJSON(archive.json())
    try {
      assert.equal(Buffer.from(revived.restore(actual.winner)).toString('hex'), native.winner_hex)
      assert.equal(Buffer.from(researchRestoreLineage(revived.lineage(actual.winner))).toString('hex'), native.winner_hex)
    } finally {
      revived.free()
    }
  } finally {
    archive.free()
  }
}
console.log(`Native/WASM Phase 7.2 parity for ${cases.length} masked searches, checkpoints, and held-out assessments.`)
