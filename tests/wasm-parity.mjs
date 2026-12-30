import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { initSync, WasmMind } from '../web/src/wasm/mind_engine.js';

const read = (file) => readFileSync(new URL(file, import.meta.url));
const reference = JSON.parse(read('./fixtures/python-reference.json'));
const native = JSON.parse(readFileSync(0, 'utf8'));
initSync({ module: read('../web/src/wasm/mind_engine_bg.wasm') });

const wasm = reference.cases.map((test) => {
    const mind = new WasmMind(test.address);
    const stats = JSON.parse(mind.statistics());
    assert.equal(stats.address, test.address);
    assert.equal(stats.parameter_count, 108_288);
    assert.equal(stats.weight_hash, test.hash, `Python hash at ${test.address}`);
    const generations = test.generations.map((run) => {
        mind.start(run.prompt, run.count, run.valid_utf8);
        const bytes = Array.from({ length: run.count }, () => mind.step());
        assert.equal(mind.step(), -1);
        assert.equal(Buffer.from(bytes).toString('hex'), run.bytes_hex);

        const context = Array.from(new TextEncoder().encode(run.prompt));
        if (!context.length) context.push(0);
        const scores = new Float32Array(256);
        mind.start(run.prompt, run.count, run.valid_utf8);
        for (const byte of bytes) {
            assert.equal(mind.stepWithLogits(scores), byte);
            const raw = mind.forward(Uint8Array.from(context.slice(-128))).slice(-256);
            for (const [index, score] of scores.entries()) {
                if (run.valid_utf8 && score === -Infinity) continue;
                assert.equal(score, raw[index]);
            }
            assert.equal(scores.indexOf(Math.max(...scores)), byte);
            context.push(byte);
        }
        assert.equal(mind.stepWithLogits(scores), -1);
        return bytes;
    });
    const logits = test.forward.map((input) => {
        const result = mind.forward(Uint8Array.from(input.tokens));
        const bytes = Buffer.alloc(result.length * 4);
        result.forEach((value, i) => bytes.writeFloatLE(value, i * 4));
        return createHash('sha256').update(bytes).digest('hex');
    });
    mind.free();
    return { address: test.address, hash: stats.weight_hash, generations, logits };
});
assert.deepEqual(wasm, native);
console.log(`Native/WASM bit parity for ${wasm.length} models, ${wasm.flatMap((result) => result.generations).length} generations and ${wasm.flatMap((result) => result.logits).length} logit tensors.`);
