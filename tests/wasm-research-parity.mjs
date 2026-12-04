import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { initSync, WasmResearchRun, WasmExperiment } from '../web/src/wasm/mind_engine.js'
initSync({ module: readFileSync(new URL('../web/src/wasm/mind_engine_bg.wasm', import.meta.url)) })
const native = JSON.parse(readFileSync(0, 'utf8'))
const run = new WasmResearchRun(JSON.stringify(native.config), new Uint8Array())
while (!JSON.parse(run.step(0)).stop_reason) {}
const outcome = run.finish('parity', 0)
try {
  outcome.assess(16, 1)
  assert.deepEqual(JSON.parse(outcome.json()), native)
  const imported = WasmExperiment.fromJSON(JSON.stringify(native))
  try {
    assert.equal(Buffer.from(imported.restore(native.winner)).toString('hex'), native.winner_hex)
  } finally {
    imported.free()
  }
} finally {
  outcome.free()
}
console.log('Native and WASM match for every candidate, mutation, greedy byte, metric, split and lineage.')
