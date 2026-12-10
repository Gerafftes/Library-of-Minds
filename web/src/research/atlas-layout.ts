import { atlasBenchmarks, atlasGroups, atlasMethods } from './atlas-types'

const button = (id: string, label: string, primary = false) =>
  `<button type="button" id="atlas-${id}"${primary ? ' class="primary"' : ''}>${label}</button>`
const options = (values: Record<string, string>) =>
  Object.entries(values).map(([id, name]) => `<option value="${id}">${name}</option>`).join('')
const select = (id: string, label: string, values: Record<string, string>) =>
  `<label>${label}<select id="atlas-${id}">${options(values)}</select></label>`
const number = (id: string, label: string, value: number, min: number, max: number) =>
  `<label>${label}<input type="number" id="atlas-${id}" value="${value}" min="${min}" max="${max}" step="1" required></label>`

export const atlasLayout = `
<section id="lab-atlas" class="lab-module" hidden>
  <h3>Behavioral Atlas</h3>
  <fieldset><legend>Quality-Diversity Lab</legend>
    <div class="lab-controls">
      ${select('benchmark', 'Benchmark', atlasBenchmarks)}
      ${select('method', 'Search method', atlasMethods)}
      ${select('scope', 'Mutation scope', { full_model: 'Full Model', frozen_core: 'Frozen Core', output_only: 'Output-only' })}
      ${number('budget', 'Logical logit budget', 1000, 8, 1000000)}
    </div>
    <details class="atlas-settings" open><summary>Population, mutations and limits</summary><div class="lab-controls">
      <label>Root seed<input id="atlas-root" value="226" maxlength="24" spellcheck="false" required></label>
      ${number('seed', 'Search seed', 73001, 0, 4294967295)}
      ${select('distribution', 'Newcomer sampler', { architecture_aware: 'Architecture-aware', uniform: 'Uniform Q8', seeded: 'Seeded Q8', sparse: 'Sparse Q8' })}
      ${number('population', 'Initial population', 8, 1, 64)}
      ${number('changes', 'Weights per mutation', 17, 1, 1024)}
      ${number('strength', 'Mutation strength', 8, 1, 127)}
      ${number('suite-seed', 'Discovery seed', 7311, 0, 4294967295)}
      ${number('rounds', 'Discovery tags', 12, 2, 64)}
      ${number('memory', 'Working memory (MiB)', 32, 4, 128)}
      ${number('archive-limit', 'Archive limit (MiB)', 32, 1, 64)}
      ${number('lineage', 'Retained lineage events', 256, 0, 4096)}
      ${number('storage', 'Local storage (MiB)', 64, 1, 256)}
    </div></details>
    <div class="lab-actions">
      ${button('start', 'Start search', true)}${button('compare', 'Compare all three')}${button('pause', 'Pause')}${button('resume', 'Resume')}${button('stop', 'Stop')}
    </div>
    <progress id="atlas-progress" aria-label="Logical logit budget" max="1" value="0" hidden></progress>
    <p id="atlas-status" class="notice" role="status">Ready</p><p id="atlas-error" class="notice error" role="alert" hidden></p>
  </fieldset>
  <div id="atlas-comparison" class="lab-scroll" hidden></div>

  <h4>Atlas Explorer</h4>
  <details><summary>Population maps and saved experiments</summary>
    <div class="lab-controls">
      ${select('filter-group', 'Model group', { '': 'All groups', ...atlasGroups })}
      ${select('filter-benchmark', 'Benchmark filter', { '': 'Both benchmarks', ...atlasBenchmarks })}
      ${select('filter-method', 'Search method filter', { '': 'All methods', ...atlasMethods })}
      <label>Saved atlas<select id="atlas-saved"><option value="">Choose an atlas</option></select></label>
      ${button('open', 'Open saved atlas')}${button('save', 'Save atlas')}${button('export', 'Export archive')}
      <label>Import archive<input id="atlas-import" type="file" accept=".json,application/json"></label>
    </div>
    <div class="lab-controls atlas-file-map">
      ${select('file-group', 'Group for Q8 files', atlasGroups)}
      <label>Map Q8 files<input id="atlas-files" type="file" multiple accept=".babel,.hex,.txt"></label>
    </div>
  </details>

  <div class="atlas-explorer">
    <figure class="atlas-figure">
      <div class="atlas-chart-header"><p id="atlas-map-name">Choose a search, Q8 files or an archive.</p>
        ${select('color', 'Color by', { count: 'Candidate count', quality: 'Elite quality' })}
      </div>
      <div class="atlas-map">
        <span class="atlas-y-label">Correct input sensitivity</span>
        <div class="atlas-grid" id="atlas-grid" role="group" aria-label="Behavioral atlas cells"></div>
        <div class="atlas-y-ticks" aria-hidden="true"><span>1</span><span>0</span></div>
        <div class="atlas-x-ticks" aria-hidden="true"><span>0</span><span>Output diversity</span><span>1</span></div>
      </div>
      <figcaption id="atlas-legend">Cell numbers show evaluated candidates.</figcaption>
      <p id="atlas-stats" class="atlas-stats" hidden></p>
      <p id="atlas-work" class="hint" hidden></p>
    </figure>

    <section class="atlas-inspector" aria-labelledby="atlas-inspector-title">
      <h4 id="atlas-inspector-title">Behavior Inspector</h4><p id="atlas-selection" class="hint">Select a cell.</p>
      <div class="lab-actions">${button('explore', 'Open elite in Complete Babel')}${button('download-model', 'Download Q8 address')}</div>
      <div id="atlas-model"></div>
    </section>
  </div>
</section>`
