import { shortLink } from '../short-link'
import { atlasLayout } from './atlas-layout'
import { distributions, families, frozenScopes, guidedFamilies, tensorScopes } from './research-types'

export const label = (value: string) => value.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())
const options = (values: readonly string[], selected = '') =>
  values.map((v) => `<option value="${v}"${v === selected ? ' selected' : ''}>${label(v)}</option>`).join('')
const select = (id: string, title: string, choices: readonly string[], selected = '') =>
  `<label>${title}<select id="lab-${id}">${options(choices, selected)}</select></label>`
const number = (id: string, title: string, value: number, min: number, max: number, step = '1') =>
  `<label>${title}<input id="lab-${id}" type="number" value="${value}" min="${min}" max="${max}" step="${step}" required></label>`
const button = (id: string, title: string, primary = false) =>
  `<button type="button" id="lab-${id}"${primary ? ' class="primary"' : ''}>${title}</button>`

export const layout = `
<header><h2>Research Lab</h2><p class="hint">Benchmark byte-level abilities, inspect Q8 weights and compare local searches. <a href="#/info/research">How the labs test a skill</a></p></header>
<div class="lab-tabs" aria-label="Research modules">${['benchmark', 'weight', 'evolution', 'reference', 'sensitivity', 'guided', 'experiment', 'frozen-core', 'atlas']
  .map(
    (m, i) => `<button type="button" data-module="${m}" aria-pressed="${i === 0}">${m === 'atlas' ? 'Behavioral Atlas' : m === 'frozen-core' ? 'Frozen Core Search' : m === 'guided' ? 'Guided Search' : label(m) + ' Lab'}</button>`
  )
  .join('')}</div>
<p role="status" id="lab-status" class="notice"></p>
<p role="alert" id="lab-error" class="notice error" hidden></p>
<section class="lab-settings" aria-label="Research inputs">
  <fieldset id="lab-model-source"><legend>Selected model</legend><div class="lab-controls">
    ${select('distribution', 'Weight distribution', distributions, 'architecture_aware')}
    <label>Model seed<input id="lab-source-seed" value="1" maxlength="24" spellcheck="false"></label>
    ${button('generate', 'Generate model')}<label>Load Q8 address<input type="file" id="lab-model-file" accept=".babel,.hex,.txt"></label>
  </div><p class="lab-id" id="lab-model-id"></p></fieldset>
  <fieldset id="lab-benchmark-settings"><legend>Benchmark</legend><div class="lab-controls">
    ${select('family', 'Task family', ['all', ...families], 'character')}
    ${number('rounds', 'Balanced rounds', 1, 1, 16)}${number('suite-seed', 'Task seed', 31, 0, 4294967295)}
  </div></fieldset>
  <fieldset id="lab-mutation-settings" hidden><legend>Signed Q8 mutation</legend><div class="lab-controls">
    ${select('mutation', 'Method', ['single', 'multiple', 'layer', 'bias', 'layer_norm', 'sparsity'], 'multiple')}
    ${number('rate', 'Rate (%)', 0.1, 0.000001, 100, 'any')}${number('strength', 'Strength (Q8 units)', 8, 1, 127)}
    ${number('cap', 'Maximum changed weights', 108288, 1, 108288)}
    <label>Tensor scope<input id="lab-scope" placeholder="All tensors, or comma-separated names"></label>
  </div></fieldset>
  <fieldset id="lab-search-settings" hidden><legend>Search budget</legend><div class="lab-controls">
    ${number('calls', 'Discovery inference calls', 96, 1, 1000000)}${number('seconds', 'Active seconds per trial', 60, 1, 86400)}
    ${number('memory', 'Working memory (MiB)', 16, 4, 64)}${number('archive-limit', 'Local archives (MiB)', 32, 1, 256)}
  </div></fieldset>
  <fieldset id="lab-guided-settings" hidden><legend>Benchmark V2</legend>
    <div class="lab-controls">
      ${guidedFamilies.map((family) => `<label class="inline"><input type="checkbox" name="guided-family" value="${family}"${family === 'character' ? ' checked' : ''}> ${label(family)}</label>`).join('')}
      ${number('guided-rounds', 'Discovery rounds per family', 8, 1, 64)}
      ${select('fitness', 'Optimization objective', ['likelihood', 'exact', 'byte_match', 'balanced', 'staged'])}
      ${number('penalty', 'Constant-output penalty', 0, 0, 1, 'any')}
    </div>
  </fieldset>
</section>
${atlasLayout}
<section id="lab-benchmark" class="lab-module">
  <h3>Benchmark Lab</h3><div class="lab-controls">${select('split', 'Evaluation set', ['discovery', 'validation'])}${button('evaluate', 'Evaluate model', true)}</div>
  <div id="lab-profile"></div>
</section>
<section id="lab-weight" class="lab-module" hidden>
  <h3>Weight Lab</h3><div class="lab-controls">${button('inspect', 'Inspect weights', true)}${button('pin', 'Keep as comparison')}
    ${number('mutation-seed', 'Mutation seed', 17, 0, 4294967295)}${button('mutate', 'Mutate selected model')}
    <label>Tensor or layer<select id="lab-tensor"><option>Whole model</option></select></label></div>
  <div class="lab-controls"><label>Saved model lineage<select id="lab-saved-lineage"><option value="">Choose a lineage</option></select></label>
    <label>Import model lineage<input type="file" id="lab-import-lineage" accept=".json"></label>${button('export-lineage', 'Export model lineage')}</div>
  <div id="lab-trail"></div><p id="lab-change-count" class="hint"></p><div id="lab-weight-result"></div>
</section>
<section id="lab-evolution" class="lab-module" hidden>
  <h3>Evolution Lab</h3><p class="hint">A mutation creates a child with its own address. The parent stays available in the lineage.</p><div class="lab-controls">
    ${select('method', 'Search method', ['evolution', 'hill', 'random', 'structured'])}${number('run-seed', 'Search seed', 7, 0, 4294967295)}
    ${select('start-source', 'Start with', ['generated_population', 'selected_model', 'address_files'])}
    <label id="lab-pop-files-label" hidden>Starting Q8 files<input type="file" id="lab-pop-files" multiple accept=".babel,.txt,.hex"></label>
    ${number('population', 'Population', 32, 1, 64)}${number('parents', 'Parents', 4, 1, 64)}${number('elites', 'Elites', 2, 0, 63)}
    ${number('immigrants', 'Random newcomers (%)', 10, 0, 100, 'any')}${number('generations', 'Generation limit', 50, 1, 100000)}
    ${number('patience', 'Plateau limit (0 disables)', 10, 0, 100000)}
  </div><div class="lab-actions">${button('start', 'Start search', true)}</div>
</section>
<section id="lab-reference" class="lab-module" hidden>
  <h3>Reference Lab</h3>
  <div class="lab-controls">
    <label>FP32 reference checkpoint<input id="lab-reference-file" type="file" accept=".safetensors"></label>
    <label>Prompt<input id="lab-reference-prompt" value="e140|A=" maxlength="128"></label>
    ${number('reference-bytes', 'Generated bytes', 1, 1, 16)}
    ${select('reference-family', 'Validation family', guidedFamilies)}
    ${button('reference-compare', 'Compare FP32 and Q8', true)}
    ${button('reference-validate', 'Run validation benchmark')}
    ${button('reference-open', 'Open Q8 in Complete Babel')}
    ${button('reference-export', 'Export Q8 address')}
  </div>
  <p><a href="${shortLink('https://github.com/Gerafftes/Library-of-Minds/blob/main/docs/reference-models.md').replaceAll('&', '&amp;')}">Reference checkpoints and training results</a></p>
  <div id="lab-reference-result"></div>
</section>
<section id="lab-sensitivity" class="lab-module" hidden>
  <h3>Sensitivity Lab</h3>
  <div class="lab-controls">
    ${select('sensitivity-source', 'Parent model', ['selected_model', 'imported_reference'])}
    ${select('sensitivity-scope', 'Tensor group or layer', tensorScopes)}
    <label>Exact tensor name (optional)<input id="lab-sensitivity-tensor"></label>
    ${select('sensitivity-operation', 'Intervention', ['coordinate', 'block', 'zero', 'reset', 'transplant'])}
    ${select('sensitivity-family', 'Discovery family', guidedFamilies)}
    ${number('sensitivity-seed', 'Intervention seed', 1701, 0, 4294967295)}
    ${button('sensitivity-run', 'Compare parent and child', true)}
    ${button('sensitivity-open', 'Open child in Complete Babel')}
  </div>
  <div id="lab-sensitivity-result"></div>
</section>
<section id="lab-guided" class="lab-module" hidden>
  <h3>Guided Search</h3>
  <div class="lab-controls">
    ${select('guided-method', 'Search strategy', ['adaptive_hill', 'adaptive_evolution', 'layer_guided', 'reference_guided', 'random', 'structured', 'evolution'])}
    ${number('guided-seed', 'Search seed', 7, 0, 4294967295)}
    ${select('guided-scope', 'Layer-guided tensor group', tensorScopes)}
    ${select('guided-mutation', 'Initial mutation operator', ['multiple', 'single', 'tensor', 'block', 'layer', 'bias', 'layer_norm', 'sparsity'])}
    ${button('guided-start', 'Start V2 search', true)}
    <label>Resume guided checkpoint<input id="lab-guided-checkpoint" type="file" accept=".json"></label>
  </div>
</section>
<section id="lab-experiment" class="lab-module" hidden>
  <h3>Experiment Lab</h3><div class="lab-controls"><label>Independent search seeds<input id="lab-seeds" value="7, 73, 733"></label>
    ${select('structured', 'Structured comparison distribution', ['architecture_aware', 'sparse', 'layer_specific', 'v1'])}
    ${button('compare', 'Compare four methods', true)}${button('compare-guided', 'Compare guided methods')}${button('export-comparison', 'Export comparison CSV')}</div>
  <p class="hint">Each method receives the same tasks and inference budget. Hill climbing and evolution start from the uniform sampler.</p>
  <p><a href="${shortLink('https://github.com/Gerafftes/Library-of-Minds/blob/main/docs/guided-discovery.md').replaceAll('&', '&amp;')}">Phase 6 results</a> · <a href="${shortLink('https://github.com/Gerafftes/Library-of-Minds/blob/main/docs/research-methodology.md').replaceAll('&', '&amp;')}">Published measurements and experiment archives</a></p><div id="lab-comparison"></div>
</section>
<section id="lab-frozen-core" class="lab-module" hidden>
  <h3>Frozen Core Search</h3>
  <div class="lab-controls">
    ${select('frozen-scope', 'Search scope', frozenScopes, 'frozen_core')}
    <label>Benchmark<select id="lab-frozen-benchmark"><option value="character">Character selection</option><option value="retrieval" selected>Two-key retrieval</option></select></label>
    ${select('frozen-method', 'Search strategy', ['evolution', 'random'])}
    <label>Initialization seed<input id="lab-frozen-initial" value="226" maxlength="24" spellcheck="false"></label>
    ${number('frozen-seed', 'Search seed', 72001, 0, 4294967295)}
    ${select('frozen-fitness', 'Fitness', ['likelihood', 'answer_mass', 'conditional_target', 'pair_exact', 'sensitivity', 'combined'])}
    ${select('frozen-size', 'Mutation size', ['absolute', 'relative'])}
    ${number('frozen-count', 'Changed weights', 17, 1, 108288)}
    ${number('frozen-rate', 'Mutation rate (%)', 0.1, 0.000001, 100, 'any')}
    ${number('frozen-strength', 'Mutation strength (Q8 units)', 8, 1, 127)}
    ${number('frozen-calls', 'Discovery logit budget', 960, 48, 1000000)}
    ${number('frozen-population', 'Population size', 8, 2, 64)}
  </div>
  <p id="lab-frozen-mask" class="hint"></p>
  <div class="lab-controls">
    ${button('frozen-start', 'Start Frozen Core Search', true)}
    <label>Comparison core seeds<input id="lab-frozen-cores" value="226, 7" spellcheck="false"></label>
    ${button('frozen-compare', 'Compare scopes and cores')}
    <label>Resume Frozen Core checkpoint<input id="lab-frozen-checkpoint" type="file" accept=".json"></label>
  </div>
  <p><a href="${shortLink('https://github.com/Gerafftes/Library-of-Minds/blob/main/docs/frozen-core-search.md').replaceAll('&', '&amp;')}">Phase 7.2 methods and results</a></p>
  <div id="lab-frozen-comparison"></div>
</section>
<section id="lab-run-panel" hidden aria-label="Search results">
  <div class="lab-actions">${button('pause', 'Pause')}${button('resume', 'Resume')}${button('stop', 'Stop')}${button('save-checkpoint', 'Export paused checkpoint')}</div>
  <div id="lab-progress"></div>
  <fieldset><legend>Experiment archive</legend><div class="lab-controls">
    <label>Saved run<select id="lab-saved"><option value="">Choose a run</option></select></label>
    <label>Import research JSON<input id="lab-import" type="file" accept=".json"></label>
    ${button('export', 'Export experiment')}${button('save', 'Save locally')}${button('replay', 'Replay discovery')}
  </div></fieldset>
  <div id="lab-result"></div><div class="lab-actions">${number('test-seed', 'Independent task seed', 31, 0, 4294967295)}${button('test', 'Test frozen winner')}${button('open', 'Open winner in Complete Babel')}${button('download', 'Export winner address')}</div>
  <div id="lab-assessment"></div><div id="lab-lineage"></div>
  <div class="lab-actions">${button('cohort', 'Analyze weight correlations')}<label id="lab-feature-label" hidden>Weight features<select id="lab-feature"></select></label></div>
  <div id="lab-associations"></div>
</section>`
