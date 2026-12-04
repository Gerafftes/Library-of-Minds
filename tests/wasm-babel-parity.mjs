import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { initSync, WasmBabelMind, WasmBabelSearch } from '../web/src/wasm/mind_engine.js';

const read = (file) => readFileSync(new URL(file, import.meta.url));
const reference = JSON.parse(read('./fixtures/babel-reference.json'));
const native = JSON.parse(readFileSync(0, 'utf8'));
const byteCount = 108288;
const maxSeed = '18446744073709551615';
const magic = Buffer.from('LOM-BABEL-Q8-V1\0');
initSync({ module: read('../web/src/wasm/mind_engine_bg.wasm') });

function create(entry) {
    if (entry.kind === 'converted') return WasmBabelMind.convertV1(entry.seed);
    if (entry.kind === 'seeded') return WasmBabelMind.seeded(entry.seed);
    const raw = new Uint8Array(byteCount);
    if (entry.kind === 'pattern') raw.forEach((_, i) => { raw[i] = i & 255; });
    if (entry.kind === 'maximum') raw.fill(255);
    if (entry.kind === 'minimum-weights') raw.fill(128);
    return WasmBabelMind.fromAddress(raw);
}

const models = reference.models.map((entry) => {
    const mind = create(entry);
    try {
        const info = JSON.parse(mind.metadata());
        assert.equal(info.model_id, entry.model_id);
        assert.equal(info.weight_hash, entry.weight_hash);
        const logits = mind.forward(Uint8Array.from(entry.tokens)).slice(-256);
        const bytesLE = Buffer.alloc(logits.length * 4);
        logits.forEach((value, i) => bytesLE.writeFloatLE(value, i * 4));
        const logitsHash = createHash('sha256').update(bytesLE).digest('hex');
        mind.start('Babel', 6, false);
        const generated = Array.from({ length: 6 }, () => mind.step());
        assert.equal(mind.step(), -1);
        const file = mind.exportFile();
        const roundtrip = WasmBabelMind.fromFile(file);
        try {
            assert.deepEqual(roundtrip.address(), mind.address());
        } finally {
            roundtrip.free();
        }
        file[magic.length] ^= 1;
        assert.throws(() => WasmBabelMind.fromFile(file));
        return {id: info.model_id, hash: info.weight_hash, logits: logitsHash, bytes: generated};
    } finally {
        mind.free();
    }
});

const searches = reference.searches.map(({ candidates, max_results, mode, strategy, prompt, target }) => {
    const config = {budget: candidates.length, address: maxSeed, max_results, mode, strategy, prompt, target};
    const initial = new Uint8Array(strategy === 'sequential' ? byteCount : 0);
    if (initial.length) initial[byteCount - 256 + 0x34] = 127;
    const search = new WasmBabelSearch(JSON.stringify(config), initial);
    try {
        let progress = JSON.parse(search.progress());
        for (let steps = 0; steps < 1000 && progress.status === 'running'; steps += 1) {
            search.step(1);
            progress = JSON.parse(search.progress());
        }
        assert.equal(progress.status, 'completed');
        const results = JSON.parse(search.results()).map(({ duration_ms, model_id, ...result }) => {
            assert(Number.isFinite(duration_ms) && duration_ms >= 0);
            const raw = search.resultAddress(result.position);
            assert.equal(raw.length, byteCount);
            assert.equal(createHash('sha256').update(magic).update(raw).digest('hex'), model_id);
            assert.equal(result.address, model_id);
            return {...result, duration_ms: 0};
        });
        return {progress, results};
    } finally {
        search.free();
    }
});
assert.deepEqual({models, searches}, native);
console.log(`Native/WASM Q8 parity for ${models.length} models and ${searches.length} searches.`);
