import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { initSync, WasmBabelMind, WasmExperiment, WasmResearchRun, researchReference } from '../web/src/wasm/mind_engine.js'

initSync({ module: readFileSync(new URL('../web/src/wasm/mind_engine_bg.wasm', import.meta.url)) })
const dir = process.argv[2]
assert(dir, 'Pass the extracted Phase 6 parity fixtures.')
const fixture = JSON.parse(readFileSync(join(dir, 'parity.json'), 'utf8'))
assert.equal(fixture.length, 48)
let maxError = 0

for (const row of fixture) {
  const file = readFileSync(join(dir, row.file))
  let logits, greedy
  if (row.file.endsWith('.babel')) {
    const mind = WasmBabelMind.fromFile(file)
    try {
      assert.equal(JSON.parse(mind.metadata()).model_id, row.model_id)
      logits = mind.forward(Buffer.from(row.prompt)).slice(-256)
      mind.start(row.prompt, row.max_bytes, false)
      greedy = Array.from({ length: row.max_bytes }, () => mind.step())
      assert.deepEqual(Buffer.from(mind.exportFile()), file)
    } finally {
      mind.free()
    }
  } else {
    const reference = JSON.parse(researchReference(file, row.prompt, row.max_bytes, ''))
    assert.equal('fp32:' + reference.provenance.fp32_weight_hash, row.model_id)
    assert.equal(reference.model_id, row.q8_id)
    logits = reference.fp32_logits
    greedy = reference.fp32
  }
  assert.equal(logits.length, 256)
  assert.deepEqual(greedy, row.generated)
  for (let i = 0; i < logits.length; i++) maxError = Math.max(maxError, Math.abs(logits[i] - row.logits[i]))
}
assert(maxError < 0.0002)
const malformed = readFileSync(join(dir, 'character.safetensors'))
malformed[malformed.length - 1] ^= 0x10
assert.throws(() => researchReference(malformed, 'e140|A=', 1, ''))
console.log(`PyTorch/Rust/WASM reference parity on ${fixture.length} FP32/Q8 cases; max WASM logit error ${maxError}.`)

const config = {
  method: 'adaptive_evolution', population: 4, parents: 2, elites: 1,
  max_calls: 400, rounds: 2, patience: 0,
  guided: { families: ['character', 'logic'], fitness: 'staged', constant_penalty: 0.1 },
}
const run = new WasmResearchRun(JSON.stringify(config), new Uint8Array())
for (let i = 0; i < 6; i++) run.step(0)
const resumed = WasmResearchRun.resumeCheckpoint(run.checkpoint(14))
assert.equal(resumed.activeMilliseconds(), 14)
const finish = (run) => {
  while (!JSON.parse(run.step(14)).stop_reason) {}
  const value = run.finish('wasm test', 14)
  try {
    return JSON.parse(value.json())
  } finally {
    value.free()
  }
}
const a = finish(run)
const b = finish(resumed)
assert.deepEqual(a.records, b.records)
assert.equal(a.winner_hex, b.winner_hex)
assert.equal(a.work.inference_calls, b.work.inference_calls)
assert(b.work.guided.resumed_calls > 0)
const archive = WasmExperiment.fromJSON(JSON.stringify(b))
try {
  assert.equal(Buffer.from(archive.restore(b.winner)).toString('hex'), b.winner_hex)
} finally {
  archive.free()
}
console.log('WASM checkpoint path and adaptive lineage reproduced under the same discovery budget.')
