import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { initSync, WasmBabelMind, researchReference } from '../web/src/wasm/mind_engine.js'

const directory = process.argv[2]
assert(directory, 'Pass the completed Phase 7.1 assessment directory.')
const module = readFileSync(new URL('../web/src/wasm/mind_engine_bg.wasm', import.meta.url))
initSync({ module })
const json = (path) => JSON.parse(readFileSync(path, 'utf8'))
const summary = json(join(directory, 'summary.json'))
const datasets = Object.fromEntries([...new Set(summary.trials.map((trial) => trial.task))]
  .map((task) => [task, json(join(directory, 'datasets', `${task}.json`))]))
const cases = []

function compareQ8(mind, expected, rows, predictions) {
  assert.equal(expected.length, rows.length * 256 * 4)
  let seconds = 0
  for (const [index, row] of rows.entries()) {
    const tokens = Buffer.from(row.prompt, 'ascii')
    const start = performance.now()
    const logits = mind.forward(tokens).subarray(-256)
    seconds += (performance.now() - start) / 1000
    assert.equal(logits.length, 256)
    const bits = new Uint32Array(logits.buffer, logits.byteOffset, 256)
    let best = 0
    for (let byte = 0; byte < 256; byte++) {
      assert.equal(bits[byte], expected.readUInt32LE((index * 256 + byte) * 4), `${row.prompt}, byte ${byte}`)
      if (logits[byte] > logits[best]) best = byte
    }
    assert.equal(best, predictions[index], row.prompt)
  }
  return seconds
}

for (const { task, seed, variant, q8_id: q8Id, fp32_weight_hash: fp32Hash, stage } of summary.trials) {
  const run = join(directory, task, String(seed), variant)
  const checkpoint = readFileSync(join(run, 'model.safetensors'))
  if (!q8Id) {
    assert.equal(variant, 'no_core')
    const [{ prompt }] = datasets[task].john_base.rows
    assert.throws(() => researchReference(checkpoint, prompt, 1, ''), /No-Core control/)
    cases.push({ task, seed, variant, incompatibleCheckpointRejected: true })
    continue
  }
  const file = readFileSync(join(run, 'model.babel'))
  const mind = WasmBabelMind.fromFile(file)
  try {
    const metadata = JSON.parse(mind.metadata())
    assert.equal(metadata.address_version, 'babel-q8-v1')
    assert.equal(metadata.address_bytes, 108_288)
    assert.equal(metadata.model_id, q8Id)
    assert.deepEqual(Buffer.from(mind.exportFile()), file)
    const hex = file.subarray(16, -32).toString('hex')
    const banks = {}
    for (const phase of ['validation', 'assessment']) {
      const { banks: reports, q8 } = json(join(run, phase, 'report.json'))
      assert.equal(metadata.weight_hash, q8.decoded_weight_hash)
      for (const [name, report] of Object.entries(reports)) {
        const { rows, paired } = datasets[task][name]
        const q8Logits = readFileSync(join(run, phase, `${name}.q8.f32le`))
        const q8Seconds = compareQ8(mind, q8Logits, rows, report.q8.predictions)
        const fp32Logits = readFileSync(join(run, phase, `${name}.fp32.f32le`))
        let fp32MaxAbsError = 0
        for (const [index, { prompt }] of rows.slice(0, paired ? 2 : 1).entries()) {
          const sample = JSON.parse(researchReference(checkpoint, prompt, 1, ''))
          assert.equal(sample.provenance.fp32_weight_hash, fp32Hash)
          assert.equal(sample.provenance.stage, stage)
          assert.equal(sample.model_id, q8Id)
          assert.equal(sample.hex, hex)
          assert.deepEqual(sample.fp32, [report.fp32.predictions[index]])
          assert.deepEqual(sample.q8, [report.q8.predictions[index]])
          mind.start(prompt, 1, false)
          assert.equal(mind.step(), report.q8.predictions[index])
          assert.equal(sample.fp32_logits.length, 256)
          for (const [byte, value] of sample.fp32_logits.entries()) {
            const expected = fp32Logits.readFloatLE((index * 256 + byte) * 4)
            fp32MaxAbsError = Math.max(fp32MaxAbsError, Math.abs(value - expected))
          }
        }
        assert(fp32MaxAbsError <= 0.0002, `${run}/${name}: FP32 logit discrepancy ${fp32MaxAbsError}`)
        banks[name] = { q8Rows: rows.length, q8Seconds, fp32Rows: paired ? 2 : 1, fp32MaxAbsError }
      }
    }
    cases.push({ task, seed, variant, q8Id, banks })
  } finally {
    mind.free()
  }
}

const counts = cases.flatMap((c) => Object.values(c.banks ?? {}))
const q8Rows = counts.reduce((total, b) => total + b.q8Rows, 0)
const fp32Rows = counts.reduce((total, b) => total + b.fp32Rows, 0)
const maxFp32Error = Math.max(...counts.map((b) => b.fp32MaxAbsError))
writeFileSync(join(directory, 'wasm.json'), JSON.stringify({
  node: process.version, wasmSha256: createHash('sha256').update(module).digest('hex'),
  q8Rows, fp32Rows, maxFp32Error, cases,
}) + '\n')
console.log(`Native/WASM: ${q8Rows} bit-identical Q8 rows, ${fp32Rows} FP32 probes (max error ${maxFp32Error}).`)
