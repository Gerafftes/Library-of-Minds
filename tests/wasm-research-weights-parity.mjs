import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { initSync, researchGenerate, researchMutate, researchWeights, WasmResearchRun } from '../web/src/wasm/mind_engine.js';

const read = (file) => readFileSync(new URL(file, import.meta.url));
const reference = JSON.parse(read('./fixtures/weight-reference.json'));
initSync({ module: read('../web/src/wasm/mind_engine_bg.wasm') });
const size = 108288;
const identity = (raw) => createHash('sha256').update('LOM-BABEL-Q8-V1\0').update(raw).digest('hex');

for (const {distribution, seed, model_id} of reference.generators) {
    const raw = researchGenerate(JSON.stringify(distribution), seed);
    assert.equal(raw.length, size);
    assert.equal(identity(raw), model_id, distribution);
}

const parent = Uint8Array.from({ length: size }, (_, i) => reference.parent_pattern[i % reference.parent_pattern.length]);
for (const {config, seed, changes, child_id} of reference.mutations) {
    const result = JSON.parse(researchMutate(parent, JSON.stringify(config), seed));
    assert.equal(identity(Buffer.from(result.hex, 'hex')), child_id);
    assert.deepEqual(result.changes, changes);
    assert.equal(identity(parent), reference.parent_id);
}

const stats = JSON.parse(researchWeights(parent));
const expected = new Array(256).fill(0);
for (const code of reference.parent_pattern) expected[code + 128] = size / reference.parent_pattern.length;
assert.deepEqual(stats.model.histogram, expected);
assert.equal(stats.model.zero_fraction, 1 / 8);
assert.equal(stats.model.boundary_fraction, 2 / 8);
assert.equal(stats.tensors.reduce((count, tensor) => count + tensor.count, 0), size);
assert.equal(stats.layers.reduce((count, layer) => count + layer.stats.count, 0), size);
console.log('Python/WASM parity for six Q8 samplers, three signed mutations, and weight statistics.');

// This hill-climb cohort contains both deep ancestry and siblings. Independently restore each
// candidate in archive order to compare its final bias norm with the batched subtree traversal.
const run = new WasmResearchRun(JSON.stringify({
    method: 'hill', distribution: 'uniform', seed: 7, generations: 48, patience: 0, max_calls: 96,
}), new Uint8Array());
while (!JSON.parse(run.step(0)).stop_reason) {}
const experiment = run.finish('cohort regression', 0);
try {
    const records = JSON.parse(experiment.json()).records;
    assert.equal(records.length, 48);
    const depths = [];
    const parents = new Set();
    const norms = records.map((record, index) => {
        const origin = record.origin;
        if (origin.kind === 'mutation') parents.add(origin.parent);
        depths.push(origin.kind === 'mutation' ? depths[origin.parent] + 1 : 0);
        const codes = experiment.restore(index).subarray(size - 256);
        const squared = codes.reduce((sum, code) => sum + ((code >= 128 ? code - 256 : code) / 256) ** 2, 0);
        return Math.sqrt(squared);
    });
    assert(Math.max(...depths) > 10);
    const ancestorEdges = depths.reduce((sum, depth) => sum + depth, 0);
    assert(ancestorEdges > 500);
    assert(parents.size < records.length - 1);
    let batches = 1;
    while (!experiment.cohortStep(1)) assert(++batches <= 2 * records.length);
    const result = JSON.parse(experiment.cohort())['byte_head.bias/l2'];
    const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
    const meanNorm = mean(norms);
    assert(Math.abs(result.mean - meanNorm) < 1e-12);
    const y = records.map(record => record.score.mean_log_probability);
    const meanY = mean(y);
    const dx = norms.map(value => value - meanNorm);
    const dy = y.map(value => value - meanY);
    const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
    const correlation = dot(dx, dy) / Math.sqrt(dot(dx, dx) * dot(dy, dy));
    assert(Math.abs(result.pearson_with_target_logp - correlation) < 1e-12);
    console.log(`WASM cohort matches ${records.length} independent restores spanning ${ancestorEdges} ancestor edges.`);
} finally {
    experiment.free();
}
