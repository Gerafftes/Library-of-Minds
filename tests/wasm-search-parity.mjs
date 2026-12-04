import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { initSync, WasmSearch } from '../web/src/wasm/mind_engine.js';

const read = (file) => readFileSync(new URL(file, import.meta.url));
const { cases } = JSON.parse(read('./fixtures/search-reference.json'));
const native = JSON.parse(readFileSync(0, 'utf8'));
initSync({ module: read('../web/src/wasm/mind_engine_bg.wasm') });

const results = cases.map(({ name, config }) => {
    const search = new WasmSearch(JSON.stringify(config));
    try {
        let progress = JSON.parse(search.progress());
        for (let steps = 0; steps < 10000 && progress.status === 'running'; steps += 1) {
            search.step(1);
            progress = JSON.parse(search.progress());
        }
        assert.notEqual(progress.status, 'running', name);
        const results = JSON.parse(search.results()).map(({ duration_ms, ...result }) => {
            assert(Number.isFinite(duration_ms) && duration_ms >= 0, name);
            return { ...result, duration_ms: 0 };
        });
        return { name, progress, results };
    } finally {
        search.free();
    }
});
assert.deepEqual(results, native);
console.log(`Native/WASM search parity for ${cases.length} Python-backed runs.`);
