import './research.css'
import { openBehavioralAtlas } from './behavioral-atlas'
import { parseAddress } from '../address'
import { babelDigest, downloadFile, hexBytes, parseBabelHex, readBabelAddressFile } from '../babel-address'
import type { BabelBytes } from '../babel-address'
import { openResearchModel } from '../babel'
import { label, layout } from './research-layout'
import {
  comparisons,
  frozenDiagnostics,
  lineage,
  node,
  pct,
  optionalPct,
  showFrozenAssessment,
  showProfiles,
  showWeights,
  table,
  trajectory,
} from './research-results'
import type { Trial } from './research-results'
import { listRuns, readRun, storeRun, markTestExposure } from './research-storage'
import type { SavedRun } from './research-storage'
import { families, frozenScopes } from './research-types'
import type {
  Archive,
  Config,
  Distribution,
  Family,
  FrozenConfig,
  FrozenMask,
  FrozenMetrics,
  FrozenScope,
  GuidedFamily,
  InterventionResult,
  ReferenceResult,
  Method,
  Mutation,
  Profile,
  Progress,
  Request,
  ModelLineage,
  StartingLineage,
  WeightStats,
} from './research-types'

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById('lab-' + id) as T
const input = (id: string) => el<HTMLInputElement>(id)
const value = (id: string) => input(id).value
function number(id: string) {
  const field = input(id)
  const n = field.valueAsNumber
  if (
    !Number.isFinite(n) ||
    n < Number(field.min) ||
    n > Number(field.max) ||
    (field.step !== 'any' && !Number.isInteger(n))
  ) {
    throw new Error(
      (field.closest('label')?.textContent?.trim() || id) +
        ' must be ' +
        (field.step === 'any' ? 'a number' : 'an integer') +
        ' between ' +
        field.min +
        ' and ' +
        field.max +
        '.'
    )
  }
  return n
}
const main = document.getElementById('research-view')!
let initialized = false
let moduleName = 'benchmark'
let busy = false,
  searching = false,
  paused = false,
  stopRequested = false
let assessingBatch = false
let guidedRunning = false
let trainedReference: ReferenceResult | undefined
let sensitivityChild: BabelBytes | undefined
const browserRuntime = () => JSON.stringify({
  platform: 'browser/WASM',
  userAgent: navigator.userAgent,
  logicalProcessors: navigator.hardwareConcurrency,
})
let worker: Worker
let reply: { op: string; resolve: (value: never) => void; reject: (reason: Error) => void } | undefined
type RestoredModel = { bytes: BabelBytes; lineage: ModelLineage }
let model: { bytes: BabelBytes; id: string; lineage?: ModelLineage } | undefined
let stats: WeightStats | undefined, reference: WeightStats | undefined
let archive: Archive | undefined, saved: SavedRun | undefined
let trials: Trial[] = []
const frozenTestSeed = 7282
type FrozenTrial = { id: string; settings: FrozenConfig; calls: number; raw: number; metrics: FrozenMetrics; held?: number }
type Association = {
  mean: number
  pearson_with_target_logp: number | null
  mean_any_exact: number | null
  mean_no_exact: number | null
}
let features: Record<string, Association> = {}
const status = (message: string) => {
  el('status').textContent = message
}
function error(message = '') {
  el('error').textContent = message
  el('error').hidden = !message
}
function setupWorker() {
  worker = new Worker(new URL('./research-worker.ts', import.meta.url), { type: 'module' })
  worker.onmessage = ({ data }) => {
    if (data.op === 'progress') {
      const p: Progress = data.value
      el('progress').textContent =
        `Generation ${p.generation} · ${p.work.models} models · ${p.work.inference_calls} calls` +
        (p.best?.fitness === undefined
          ? (p.best ? ' · best log P ' + p.best.mean_log_probability.toFixed(4) : '')
          : ' · discovery fitness ' + p.best.fitness.toFixed(4)) +
        (p.operator_counts ? ' · improving mutations ' +
          p.operator_counts.reduce((sum, op) => sum + op.improvements, 0) : '')
    } else if (data.op === 'checkpoint') {
      downloadFile('library-of-minds-search-checkpoint.json', new Blob([data.value], { type: 'application/json' }))
      status('Paused search checkpoint exported.')
    } else if (data.op === 'paused' || data.op === 'resumed') {
      paused = data.op === 'paused'
      status(paused ? 'Paused. Active time is frozen.' : 'Search running.')
      controls()
    } else if (reply && (data.op === reply.op || data.op === 'error')) {
      const pending = reply
      reply = undefined
      if (data.op === 'error') pending.reject(new Error(data.value))
      else pending.resolve(data.value as never)
    }
  }
  worker.onerror = (event) => {
    const message = event.message || 'Research worker stopped unexpectedly.'
    reply?.reject(new Error(message))
    reply = undefined
    error(message)
    worker.terminate()
    setupWorker()
  }
}
function rpc<T>(request: Request, response: string): Promise<T> {
  if (reply) return Promise.reject(new Error('A worker operation is still active.'))
  return new Promise((resolve, reject) => {
    reply = { op: response, resolve, reject }
    worker.postMessage(request)
  })
}
async function action(work: () => Promise<void>) {
  if (busy) return
  busy = true
  error()
  controls()
  try {
    await work()
  } catch (e) {
    error(e instanceof Error ? e.message : String(e))
    status('Action stopped.')
  } finally {
    busy = false
    searching = false
    assessingBatch = false
    paused = false
    controls()
  }
}
function controls() {
  main
    .querySelectorAll<
      HTMLInputElement | HTMLButtonElement | HTMLSelectElement
    >('fieldset input,fieldset select,fieldset button,.lab-module button,.lab-module input,.lab-module select,#lab-run-panel button')
    .forEach((field) => {
      field.disabled = busy
    })
  el<HTMLButtonElement>('pause').disabled = !searching || paused || stopRequested
  el<HTMLButtonElement>('resume').disabled = !searching || !paused || stopRequested
  el<HTMLButtonElement>('stop').disabled = !(searching || assessingBatch) || stopRequested
  for (const id of ['save', 'export', 'replay']) el<HTMLButtonElement>(id).disabled = busy || !saved
  for (const id of ['test', 'open', 'download'])
    el<HTMLButtonElement>(id).disabled = busy || !archive?.winner_hex
  el<HTMLButtonElement>('export-lineage').disabled = busy || !model?.lineage
  el<HTMLButtonElement>('cohort').disabled = busy || !archive?.work.models
  el<HTMLButtonElement>('export-comparison').disabled = busy || !trials.length
  el<HTMLButtonElement>('test').disabled ||= !!saved?.imported || !!archive?.assessment || !!archive?.guided_assessment || !!archive?.frozen_core?.assessment
  el<HTMLButtonElement>('save-checkpoint').disabled = !searching || !paused || !guidedRunning || stopRequested
  el<HTMLButtonElement>('reference-open').disabled = busy || !trainedReference
  el<HTMLButtonElement>('reference-export').disabled = busy || !trainedReference
  el<HTMLButtonElement>('sensitivity-open').disabled = busy || !sensitivityChild
}
function showModule(name: string) {
  moduleName = name
  for (const section of main.querySelectorAll<HTMLElement>('.lab-module')) section.hidden = section.id !== 'lab-' + name
  main
    .querySelectorAll<HTMLButtonElement>('[data-module]')
    .forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.module === name)))
  const frozen = name === 'frozen-core'
  const search = ['evolution', 'experiment', 'guided', 'frozen-core'].includes(name)
  el('model-source').hidden = ['experiment', 'reference', 'frozen-core', 'atlas'].includes(name)
  el('mutation-settings').hidden = frozen || (!search && name !== 'weight')
  el('search-settings').hidden = !search
  input('calls').closest('label')!.hidden = frozen
  el('guided-settings').hidden = name !== 'guided' && name !== 'experiment'
  el('benchmark-settings').hidden = !['benchmark', 'evolution', 'experiment'].includes(name)
  el('run-panel').hidden = !search
  const all = el<HTMLSelectElement>('family').querySelector<HTMLOptionElement>('option[value=all]')!
  all.disabled = search
  if (all.disabled && all.selected) input('family').value = 'character'
  if (location.hash === '#/research')
    document.querySelector<HTMLAnchorElement>('.skip')!.href =
      name === 'experiment' ? '#lab-seeds' : name === 'reference' ? '#lab-reference-file' :
      frozen ? '#lab-frozen-scope' : name === 'atlas' ? '#atlas-benchmark' : '#lab-distribution'
  if (name === 'atlas') openBehavioralAtlas()
  controls()
  if (frozen && !busy) void action(showFrozenMask)
}
async function choose(bytes: BabelBytes, trail?: ModelLineage) {
  const id = hexBytes(await babelDigest(bytes))
  model = { id, bytes, lineage: trail }
  const tree = el('trail')
  tree.replaceChildren()
  if (trail) {
    const details = node('details')
    details.append(
      node('summary', 'Lineage · ' + trail.edges.length + ' mutations'),
      node('p', 'Root ' + trail.root_id),
      table(
        ['Parent', 'Child', 'Method', 'Seed', 'Changed weights'],
        trail.edges.map((e) => [
          e.parent_id.slice(0, 12),
          e.model_id.slice(0, 12),
          e.mutation.method,
          e.seed,
          e.changes.length,
        ])
      )
    )
    tree.append(details)
  }
  stats = undefined
  el('model-id').textContent = 'Q8 model ' + id
  el('profile').replaceChildren()
  el('weight-result').replaceChildren()
  el('change-count').textContent = ''
}
async function selected() {
  if (!model) await generateModel()
  return model!
}
async function generateModel() {
  const bytes = await rpc<BabelBytes>(
    { op: 'generate', distribution: value('distribution') as Distribution, seed: value('source-seed') },
    'model'
  )
  await choose(bytes)
  status('Selected a reproducible ' + label(value('distribution')).toLowerCase() + ' Q8 model.')
}
async function inspect() {
  stats ??= await rpc<WeightStats>({ op: 'weights', bytes: (await selected()).bytes }, 'weights')
  const selector = el<HTMLSelectElement>('tensor'),
    prior = selector.value
  selector.replaceChildren(new Option('Whole model', 'model'))
  for (const l of stats.layers) selector.add(new Option('Layer · ' + l.layer, l.layer))
  for (const t of stats.tensors) selector.add(new Option(t.name + ' · ' + t.group, t.name))
  if (Array.from(selector.options).some((o) => o.value === prior)) selector.value = prior
  showWeights(el('weight-result'), stats, reference, selector.value)
}
function mutation(): Mutation {
  return {
    method: value('mutation'),
    rate: number('rate') / 100,
    strength: number('strength'),
    max_changes: number('cap'),
    tensors: value('scope')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean),
  }
}
function config(method: Method, seed: number, guided = false): Config {
  return {
    method,
    seed,
    distribution: value('distribution') as Distribution,
    family: value('family') as Family,
    benchmark_seed: number('suite-seed'),
    rounds: number(guided ? 'guided-rounds' : 'rounds'),
    population: number('population'),
    parents: number('parents'),
    elites: number('elites'),
    immigrants: number('immigrants') / 100,
    generations: number('generations'),
    patience: number('patience'),
    max_calls: number('calls'),
    time_ms: number('seconds') * 1000,
    memory_mib: number('memory'),
    mutation: mutation(),
  }
}
function guidedConfig(method: Method, seed: number): Config {
  const c = config(method, seed, true)
  const families = Array.from(main.querySelectorAll<HTMLInputElement>('input[name="guided-family"]:checked'),
    (field) => field.value as GuidedFamily)
  const reference = method === 'reference_guided' ? trainedReference : undefined
  if (method === 'reference_guided' && (!reference || reference.provenance.stage === 'untrained'))
    throw new Error('Compare a trained checkpoint in Reference Lab to use it as an explicit reference root.')
  c.guided = { families, fitness: value('fitness'), constant_penalty: number('penalty') }
  if (reference) c.guided.reference = {
    model_id: reference.model_id, fp32_weight_hash: reference.provenance.fp32_weight_hash,
  }
  c.mutation.method = value('guided-mutation')
  c.generations = 100000
  c.patience = 0
  return c
}

function frozenFields() {
  const absolute = value('frozen-size') === 'absolute'
  input('frozen-count').closest('label')!.hidden = !absolute
  input('frozen-rate').closest('label')!.hidden = absolute
  const fitness = el<HTMLSelectElement>('frozen-fitness')
  const pair = Array.from(fitness.options).find((o) => o.value === 'pair_exact')!
  pair.disabled = value('frozen-benchmark') !== 'retrieval'
  if (pair.selected && pair.disabled) fitness.value = 'likelihood'
}

async function showFrozenMask() {
  frozenFields()
  const scope = value('frozen-scope') as FrozenScope
  const mask = await rpc<FrozenMask>({ op: 'frozenMask', scope }, 'frozenMask')
  el('frozen-mask').textContent = `${mask.mutable_parameters.toLocaleString()} mutable · ${mask.frozen_parameters.toLocaleString()} frozen`
}

function frozenConfig(scope = value('frozen-scope') as FrozenScope, initial = value('frozen-initial')): Config {
  const benchmark = value('frozen-benchmark') as FrozenConfig['benchmark']
  const absolute = value('frozen-size') === 'absolute'
  const population = number('frozen-population')
  return {
    method: value('frozen-method') as Method, distribution: 'uniform',
    family: benchmark === 'character' ? 'character' : 'copy', seed: number('frozen-seed'),
    benchmark_seed: 7211, rounds: benchmark === 'character' ? 12 : 2,
    population, parents: 2, elites: 1, immigrants: population > 2 ? 1 / population : 0,
    generations: 100000, patience: 0, max_calls: Math.floor(number('frozen-calls') / 48) * 48,
    memory_mib: number('memory'), time_ms: number('seconds') * 1000,
    mutation: { method: 'multiple', rate: absolute ? 0.001 : number('frozen-rate') / 100,
      strength: number('frozen-strength'), max_changes: 108288, tensors: [] },
    frozen_core: { scope, initialization_seed: parseAddress(initial), benchmark,
      mutation_size: absolute ? { mode: 'absolute', count: number('frozen-count') } : { mode: 'relative' },
      fitness: value('frozen-fitness') as FrozenConfig['fitness'] },
  }
}

async function startingPopulation(): Promise<Uint8Array> {
  if (value('start-source') === 'generated_population') return new Uint8Array()
  if (value('start-source') === 'selected_model') return (await selected()).bytes
  const files = Array.from(input('pop-files').files ?? [])
  if (!files.length || files.length > number('population'))
    throw new Error('Select one to population-size address files.')
  const population = new Uint8Array(files.length * 108288)
  for (const [i, file] of files.entries()) population.set(await readBabelAddressFile(file), i * 108288)
  return population
}
function renderArchive() {
  if (!archive || !saved) return
  const a = archive,
    w = a.work
  features = {}
  el('associations').replaceChildren()
  el('feature-label').hidden = true
  const origin = saved.imported
    ? 'Imported · unverified'
    : a.config.frozen_core
      ? 'Frozen Core Search · ' + label(a.config.frozen_core.scope)
      : a.config.guided?.reference
      ? 'Reference-guided · trained root'
      : a.config.guided
        ? 'Benchmark V2 discovery'
        : a.config.method === 'evolution' || a.config.method === 'hill'
      ? 'Targeted optimization · discovery'
      : a.config.method === 'random'
        ? 'Random discovery'
        : 'Structured discovery'
  el('result').replaceChildren(
    node('h4', origin + ' · ' + label(a.config.method)),
    table(
      ['Stop reason', 'Models', 'Calls', 'Tasks', 'Target bytes', 'Cache hits', 'Active ms', 'Accounted MiB'],
      [
        [
          label(a.stop_reason),
          w.models,
          w.inference_calls,
          w.tasks,
          w.target_bytes,
          w.cache_hits,
          w.elapsed_ms,
          (w.peak_accounted_bytes / 1048576).toFixed(2),
        ],
      ]
    )
  )
  if (a.winner !== null) {
    const winner = a.records[a.winner]
    const provenance =
      winner.origin.kind === 'mutation'
        ? 'Mutated descendant'
        : winner.origin.kind === 'supplied'
          ? 'Supplied starting model'
          : winner.origin.kind === 'seeded' ? 'Untrained seed root' : 'Independent sample'
    el('result').append(
      node('p', provenance + ' · generation ' + winner.generation + ' · ' + winner.id.slice(0, 16))
    )
  }
  if (w.guided) el('result').append(table(
    ['Prompt bytes', 'Processed tokens', 'Proposal μs', 'Checkpoint replay calls'],
    [[w.guided.prompt_bytes, w.guided.processed_tokens, w.guided.proposal_micros, w.guided.resumed_calls]]
  ))
  if (a.frozen_core && w.frozen_core) {
    const { mask, root_id, frozen_before, frozen_after } = a.frozen_core
    const { transformer_calls, readouts, cached_readouts, mutated_codes, mutation_delta_q8 } = w.frozen_core
    const details = node('details')
    details.append(node('summary', 'Frozen tensors and SHA-256'), node('p', 'Untrained root ' + root_id),
      table(['Tensor', 'Before', 'After'], frozen_before.map((entry, i) =>
        [entry.tensor, entry.sha256, frozen_after?.[i]?.sha256 ?? '—'])))
    el('result').append(table(
      ['Mutable parameters', 'Frozen parameters', 'Transformer calls', 'Readouts', 'Cached readouts', 'Changed codes', 'Total Q8 change'],
      [[mask.mutable_parameters, mask.frozen_parameters, transformer_calls, readouts, cached_readouts, mutated_codes, mutation_delta_q8]]
    ), details)
    const metrics = a.winner === null ? undefined : a.records[a.winner].score.frozen_core
    if (metrics) el('result').append(frozenDiagnostics(metrics))
  }
  if (a.history.length) el('result').append(trajectory(a.history, !!(a.config.guided || a.config.frozen_core)))
  if (a.discovery) {
    const p = node('div')
    showProfiles(p, [a.discovery])
    el('result').append(p)
  }
  const out = el('assessment')
  out.replaceChildren()
  if (a.assessment) {
    showProfiles(out, [a.assessment.validation, a.assessment.held_out])
    out.prepend(
      node(
        'h4',
        saved.imported
          ? 'Imported test claims · unverified'
          : a.assessment.exploratory
            ? 'Exploratory retest · previously opened test family'
            : a.assessment.confirmed
              ? 'Independent evidence for ' + label(a.config.family)
              : 'Independently tested · ability not demonstrated'
      )
    )
  }
  if (a.guided_assessment) {
    out.append(node('h4', saved.imported ? 'Imported V2 results · unverified' :
      a.guided_assessment.exploratory ? 'V2 assessment · published task banks' : 'Frozen V2 assessment'))
    out.append(table(
      ['Family', 'Partition', 'Exact', '95% interval', 'Gain over baseline', 'Calls'],
      a.guided_assessment.results.map((r) => [label(r.suite.family), label(r.suite.partition),
        pct(r.profile.exact_rate), r.exact_ci95.map(pct).join(' to '), pct(r.advantage_over_baseline),
        r.profile.inference_calls])
    ))
  }
  if (a.frozen_core?.assessment) showFrozenAssessment(out, a.frozen_core.assessment, saved.imported)
  lineage(
    el('lineage'),
    a,
    (i) =>
      void action(async () => {
        const m = await rpc<RestoredModel>({ op: 'restore', text: saved!.text, index: i }, 'lineage')
        await choose(m.bytes, m.lineage)
        showModule('weight')
        await inspect()
        status('Reconstructed model ' + model!.id)
      })
  )
  controls()
}
async function refreshSaved() {
  const entries = await listRuns()
  const list = el<HTMLSelectElement>('saved')
  list.replaceChildren(new Option('Choose a run', ''))
  const paths = el<HTMLSelectElement>('saved-lineage')
  paths.replaceChildren(new Option('Choose a lineage', ''))
  for (const e of entries) {
    if (e.kind !== 'atlas') (e.kind === 'lineage' ? paths : list).add(new Option(e.title, e.id))
  }
  list.value = saved?.id ?? ''
}
function display(text: string, imported: boolean, id = crypto.randomUUID() as string) {
  archive = JSON.parse(text) as Archive
  const c = archive.config
  input('test-seed').value = String(c.frozen_core ? (archive.frozen_core?.assessment?.seed ?? frozenTestSeed) :
    (archive.assessment?.held_out.examples[0]?.seed ?? c.benchmark_seed))
  const subject = c.frozen_core ? `${label(c.frozen_core.scope)} · ${label(c.frozen_core.benchmark)} · core ${c.frozen_core.initialization_seed}` : label(c.family)
  const title =
    `${label(c.method)} · ${subject} · seed ${c.seed} · ${archive.work.models} models` +
    (imported ? ' · imported' : '')
  saved = { id, title, text, imported, bytes: new Blob([text]).size }
  renderArchive()
}
async function persist() {
  if (!saved) return
  await storeRun(saved, number('archive-limit') * 1048576)
  await refreshSaved()
}
async function runSearch(request: Request, guided: boolean, message: string) {
  searching = true
  paused = false
  guidedRunning = guided
  controls()
  status(message)
  try {
    return await rpc<string>(request, 'finished')
  } finally {
    searching = false
    paused = false
    guidedRunning = false
    controls()
  }
}
function runOne(c: Config, starts: Uint8Array, lineages?: StartingLineage[]) {
  return runSearch({ op: 'start', config: c, starts, runtime: browserRuntime(), lineages },
    !!(c.guided || c.frozen_core), c.frozen_core ?
      `Running ${label(c.frozen_core.scope)} · core ${c.frozen_core.initialization_seed}` : 'Running ' + label(c.method) + ' · seed ' + c.seed)
}
function trial(a: Archive): Trial {
  const w = a.work
  return {
    title: saved!.title,
    method: a.config.method,
    seed: a.config.seed,
    calls: w.inference_calls,
    models: w.models,
    tasks: w.tasks,
    bytes: w.target_bytes,
    ms: w.elapsed_ms,
    memory: w.peak_accounted_bytes,
    best: a.discovery!.mean_log_probability,
    exact: a.discovery!.exact_rate,
    assessment: a.guided_assessment ? 'published task banks' : !a.assessment ? 'untested' :
      a.assessment.exploratory ? 'exploratory' : 'independent',
    held: a.assessment?.held_out.exact_rate ?? null,
    interpolation: a.guided_assessment?.results.filter((r) => r.suite.partition === 'interpolation')
      .map((r) => `${label(r.suite.family)} ${pct(r.profile.exact_rate)}`).join(' / '),
    extrapolation: a.guided_assessment?.results.filter((r) => r.suite.partition === 'extrapolation')
      .map((r) => `${label(r.suite.family)} ${pct(r.profile.exact_rate)}`).join(' / '),
    fitness: a.winner == null ? undefined : a.records[a.winner].score.fitness,
    history: a.history,
  }
}
async function compare(guided = false) {
  const entries = value('seeds')
    .split(',')
    .map((s) => s.trim())
  const seeds = entries.map(Number)
  if (
    entries.some((s) => !/^\d+$/.test(s)) ||
    seeds.some((n) => n > 0xffffffff) ||
    seeds.length < 2 ||
    seeds.length > 8 ||
    new Set(seeds).size !== seeds.length
  )
    throw new Error('Enter two to eight distinct unsigned 32-bit seeds.')
  trials = []
  stopRequested = false
  const ids: string[] = []
  const methods: Method[] = guided ? ['random', 'evolution', 'adaptive_hill', 'adaptive_evolution'] :
    ['random', 'structured', 'hill', 'evolution']
  for (const seed of seeds)
    for (const method of methods) {
      if (stopRequested) return
      const c = guided ? guidedConfig(method, seed) : config(method, seed)
      Object.assign(c, {
        population: 8,
        parents: 2,
        elites: 1,
        generations: 100000,
        patience: 0,
        distribution: method === 'structured' ? value('structured') : 'uniform',
      })
      const text = await runOne(c, new Uint8Array())
      display(text, false)
      if (archive!.discovery) {
        trials.push(trial(archive!))
        comparisons(el('comparison'), trials)
      }
      await persist()
      if (archive!.stop_reason !== 'inference_budget') {
        status(
          'Comparison incomplete · ' +
            label(archive!.stop_reason) +
            '. Saved trials retain their measured budgets.'
        )
        return
      }
      ids.push(saved!.id)
    }
  // Selection for every arm is frozen before opening the first held-out suite.
  assessingBatch = true
  controls()
  const exploratory = guided || await markTestExposure(archive!.generator_version, archive!.config.family)
  const comparisonCount = ids.length * 3 * (archive!.config.guided?.families.length ?? 1)
  const benchmarkSeed = archive!.config.benchmark_seed
  status(guided ? 'Testing frozen finalists on published V2 task banks.' : 'Testing frozen finalists on independent tasks.')
  for (const [i, id] of ids.entries()) {
    if (stopRequested) {
      status('Comparison testing stopped. Completed assessments are saved.')
      return
    }
    const entry = await readRun(id)
    if (!entry) throw new Error('A comparison archive is unavailable.')
    display(
      await rpc<string>(
        guided
          ? { op: 'assessGuided', text: entry.text, comparisons: comparisonCount, exploratory, seed: benchmarkSeed }
          : { op: 'assess', text: entry.text, rounds: 32, finalists: ids.length, exploratory, seed: benchmarkSeed },
        'assessed'
      ),
      false,
      id
    )
    trials[i] = trial(archive!)
    await persist()
    comparisons(el('comparison'), trials)
  }
  comparisons(el('comparison'), trials)
  status(
    exploratory
      ? 'Comparison complete. Exploratory retests are saved locally.'
      : 'Comparison complete. Independent assessments are saved locally.'
  )
}

function showFrozenComparison(results: FrozenTrial[]) {
  const comparison = table(
    ['Scope', 'Core seed', 'Calls', 'Discovery exact', 'Pair exact', 'Answer mass', 'Conditional accuracy',
      'Correct reactions', 'Held-out primary score', 'Archive'],
    results.map((r) => [label(r.settings.scope), r.settings.initialization_seed, r.calls, pct(r.raw),
      optionalPct(r.metrics.pair_exact), pct(r.metrics.answer_mass), pct(r.metrics.conditional_accuracy),
      pct(r.metrics.correct_sensitivity), optionalPct(r.held ?? null), ''])
  )
  comparison.querySelectorAll('tbody tr').forEach((row, i) => {
    const show = node('button', 'Show run')
    show.type = 'button'
    show.setAttribute('aria-label', `Show ${label(results[i].settings.scope)}, core ${results[i].settings.initialization_seed}`)
    show.onclick = () => void action(async () => {
      const entry = await readRun(results[i].id)
      if (!entry) throw new Error('The saved comparison run is unavailable.')
      display(entry.text, entry.imported, entry.id)
      status('Opened the comparison run.')
    })
    row.lastElementChild!.append(show)
  })
  el('frozen-comparison').replaceChildren(comparison)
  controls()
}

async function frozenAssessment(entry: SavedRun, seed: number, comparisons: number, exploratory: boolean) {
  const text = await rpc<string>({ op: 'assessFrozen', text: entry.text, seed, rounds: 16, comparisons, exploratory }, 'assessed')
  display(text, false, entry.id)
  await persist()
}

async function compareFrozen() {
  const seeds = value('frozen-cores').split(',').map(parseAddress)
  if (seeds.length < 2 || seeds.length > 8 || new Set(seeds).size !== seeds.length) {
    throw new Error('Enter two to eight distinct initialization seeds.')
  }
  stopRequested = false
  const results: FrozenTrial[] = []
  el('frozen-comparison').replaceChildren()
  for (const seed of seeds) for (const scope of frozenScopes) {
    if (stopRequested) return
    const settings = frozenConfig(scope, seed)
    display(await runOne(settings, new Uint8Array()), false)
    await persist()
    if (archive!.winner !== null) {
      const score = archive!.records[archive!.winner].score
      results.push({ id: saved!.id, settings: settings.frozen_core!, calls: archive!.work.inference_calls,
        raw: score.exact_rate, metrics: score.frozen_core! })
      showFrozenComparison(results)
    }
    if (archive!.stop_reason !== 'inference_budget') {
      status('Comparison paused before the full budget. Completed runs are saved.')
      return
    }
  }

  // Hold out every test bank until the last discovery run is frozen.
  assessingBatch = true
  controls()
  const exploratory = await markTestExposure(archive!.generator_version, results[0].settings.benchmark)
  status('Testing the frozen winners on fresh tags and changed prompts.')
  for (const result of results) {
    if (stopRequested) {
      status('Testing stopped. Completed assessments are saved.')
      return
    }
    const entry = await readRun(result.id)
    if (!entry) throw new Error('A saved comparison run is unavailable.')
    await frozenAssessment(entry, frozenTestSeed, results.length * 7, exploratory)
    const base = archive!.frozen_core!.assessment!.held_out[0]
    result.held = base.metrics.pair_exact ?? base.profile.exact_rate
    showFrozenComparison(results)
  }
  status(exploratory ? 'Comparison complete. The test banks were previously opened.' : 'Comparison and held-out assessments complete.')
}

function sameFrozenMetrics(a: FrozenMetrics | undefined, b: FrozenMetrics | undefined) {
  if (!a || !b) return a === b
  return (Object.keys(a) as (keyof FrozenMetrics)[]).every((key) => {
    const next = a[key], old = b[key]
    return next === null || old === null ? next === old : Math.abs(next - old) < 1e-10
  })
}

export function openResearch() {
  if (initialized) return
  initialized = true
  main.innerHTML = layout
  setupWorker()
  main
    .querySelectorAll<HTMLButtonElement>('[data-module]')
    .forEach((b) => (b.onclick = () => showModule(b.dataset.module!)))
  const on = (id: string, work: () => Promise<void>) =>
    el(id).addEventListener('click', () => void action(work))
  on('generate', generateModel)
  input('model-file').onchange = () =>
    void action(async () => {
      const file = input('model-file').files?.[0]
      if (file) {
        await choose(await readBabelAddressFile(file))
        status('Loaded full Q8 address.')
      }
      input('model-file').value = ''
    })
  on('evaluate', async () => {
    const m = await selected()
    const result = await rpc<Profile[]>(
      {
        op: 'benchmark',
        bytes: m.bytes,
        id: m.id,
        families: value('family') === 'all' ? families : [value('family') as Family],
        split: value('split'),
        seed: number('suite-seed'),
        rounds: number('rounds'),
      },
      'profile'
    )
    showProfiles(el('profile'), result)
    status('Benchmark complete. Generated bytes and teacher-forced target likelihood are shown separately.')
  })
  on('inspect', inspect)
  on('pin', async () => {
    await inspect()
    reference = stats
    status('Comparison model retained. Select or mutate a second model.')
  })
  async function saveTrail(m: RestoredModel) {
    const trail = m.lineage
    const id = trail.edges.at(-1)?.model_id ?? trail.root_id
    const text = JSON.stringify(trail)
    await storeRun(
      {
        kind: 'lineage',
        id: 'lineage-' + id,
        title: id.slice(0, 16) + ' · ' + trail.edges.length + ' mutations',
        text,
        imported: false,
        bytes: new Blob([text]).size,
      },
      number('archive-limit') * 1048576
    )
    await refreshSaved()
  }
  on('mutate', async () => {
    await inspect()
    reference = stats
    const child = await rpc<RestoredModel>(
      {
        op: 'mutate',
        bytes: model!.bytes,
        lineage: model!.lineage,
        seed: String(number('mutation-seed')),
        mutation: mutation(),
      },
      'mutation'
    )
    await choose(child.bytes, child.lineage)
    await inspect()
    el('change-count').textContent =
      child.lineage.edges.at(-1)!.changes.length + ' changed parameters. The comparison shows the parent.'
    await saveTrail(child)
    status('Mutated child and lineage saved.')
  })
  on('export-lineage', async () =>
    downloadFile(
      'model-lineage.json',
      new Blob([JSON.stringify(model!.lineage)], { type: 'application/json' })
    )
  )
  el('saved-lineage').onchange = () =>
    void action(async () => {
      const entry = await readRun(value('saved-lineage'))
      if (!entry) return
      const m = await rpc<RestoredModel>({ op: 'readLineage', text: entry.text }, 'lineage')
      await choose(m.bytes, m.lineage)
      await inspect()
    })
  input('import-lineage').onchange = () =>
    void action(async () => {
      const f = input('import-lineage').files?.[0]
      input('import-lineage').value = ''
      if (!f) return
      if (f.size > 64 * 1048576) throw new Error('Lineage exceeds 64 MiB.')
      const m = await rpc<RestoredModel>({ op: 'readLineage', text: await f.text() }, 'lineage')
      await choose(m.bytes, m.lineage)
      await saveTrail(m)
      await inspect()
    })
  el('tensor').onchange = () => {
    if (stats) showWeights(el('weight-result'), stats, reference, value('tensor'))
  }
  el('start-source').onchange = () => {
    el('pop-files-label').hidden = value('start-source') !== 'address_files'
  }
  on('start', async () => {
    stopRequested = false
    const starts = await startingPopulation()
    const text = await runOne(
      config(value('method') as Method, number('run-seed')),
      starts,
      value('start-source') === 'selected_model' && model?.lineage
        ? [{ slot: 0, lineage: model.lineage }]
        : undefined
    )
    display(text, false)
    await persist()
    status('Search frozen · ' + label(archive!.stop_reason) + '.')
  })
  on('compare', () => compare())
  on('compare-guided', () => compare(true))
  on('frozen-compare', compareFrozen)
  el('frozen-scope').onchange = () => void action(showFrozenMask)
  el('frozen-benchmark').onchange = frozenFields
  el('frozen-size').onchange = frozenFields
  on('frozen-start', async () => {
    stopRequested = false
    display(await runOne(frozenConfig(), new Uint8Array()), false)
    await persist()
    status('Search frozen · ' + label(archive!.stop_reason) + '.')
  })
  on('guided-start', async () => {
    stopRequested = false
    const c = guidedConfig(value('guided-method') as Method, number('guided-seed'))
    if (c.method === 'layer_guided') c.mutation.tensors = await rpc<string[]>(
      { op: 'tensorScope', scope: value('guided-scope') }, 'tensorScope')
    const starts = c.guided?.reference ? parseBabelHex(trainedReference!.hex) : new Uint8Array()
    const text = await runOne(c, starts)
    display(text, false)
    await persist()
    status('Guided search frozen · ' + label(archive!.stop_reason) + '.')
  })
  for (const id of ['guided-checkpoint', 'frozen-checkpoint']) {
    input(id).onchange = () => void action(async () => {
      const file = input(id).files?.[0]
      input(id).value = ''
      if (!file) return
      if (file.size > 324864) throw new Error('Checkpoint exceeds the file limit.')
      stopRequested = false
      const text = await runSearch({ op: 'resumeCheckpoint', text: await file.text(), runtime: browserRuntime() },
        true, 'Replaying the saved search prefix and resuming.')
      display(text, false)
      await persist()
      status('Resumed search frozen · ' + label(archive!.stop_reason) + '.')
    })
  }
  el('save-checkpoint').onclick = () => worker.postMessage({ op: 'checkpoint' })
  input('reference-file').onchange = () => {
    trainedReference = undefined
    el('reference-result').replaceChildren()
    controls()
  }
  async function compareReference(benchmark: boolean) {
    const file = input('reference-file').files?.[0]
    if (!file || file.size > 498688) throw new Error('Choose a versioned FP32 reference checkpoint.')
    const result = await rpc<ReferenceResult>({
      op: 'reference', bytes: new Uint8Array(await file.arrayBuffer()),
      prompt: value('reference-prompt'), maxBytes: number('reference-bytes'),
      suite: benchmark ? { family: value('reference-family') as GuidedFamily, partition: 'validation',
        seed: 6201, rounds: 64 } : undefined,
    }, 'reference')
    trainedReference = result
    const out = el('reference-result')
    const checksum = node('p', 'FP32 weight checksum ' + result.provenance.fp32_weight_hash)
    const modelId = node('p', 'Babel model ID ' + result.model_id)
    checksum.className = modelId.className = 'lab-id'
    out.replaceChildren(node('h4', label(result.provenance.stage) +
      (result.provenance.family ? ' · ' + label(result.provenance.family) : ' initialization')),
      checksum, modelId,
      table(['Format', 'Greedy bytes (hex)'], [['FP32', hexBytes(result.fp32, ' ')], ['Q8', hexBytes(result.q8, ' ')]]))
    if (result.assessment) {
      const [fp32, q8] = result.assessment
      out.append(table(['Validation', 'Exact', '95% interval', 'Target log P'],
        [['FP32', fp32], ['Q8', q8]].map(([label, row]) => {
          const r = row as typeof fp32
          return [label as string, pct(r.profile.exact_rate), r.exact_ci95.map(pct).join(' to '),
            r.profile.mean_log_probability.toFixed(4)]
        })))
    }
    status('FP32 and Q8 compared locally.')
  }
  on('reference-compare', () => compareReference(false))
  on('reference-validate', () => compareReference(true))
  on('reference-open', async () => openResearchModel(parseBabelHex(trainedReference!.hex)))
  on('reference-export', async () => downloadFile(trainedReference!.model_id + '.hex',
    new Blob([trainedReference!.hex], { type: 'text/plain' })))
  on('sensitivity-open', async () => openResearchModel(sensitivityChild!))
  on('sensitivity-run', async () => {
    const operation = value('sensitivity-operation')
    const ref = trainedReference && trainedReference.provenance.stage !== 'untrained'
      ? parseBabelHex(trainedReference.hex) : undefined
    const referenceParent = value('sensitivity-source') === 'imported_reference'
    if ((referenceParent || operation === 'transplant') && !ref)
      throw new Error('Compare a trained model in Reference Lab first.')
    const bytes = referenceParent ? ref! : (await selected()).bytes
    const result = await rpc<InterventionResult>({
      op: 'intervention', bytes, donor: operation === 'transplant' ? ref! : new Uint8Array(),
      config: { scope: value('sensitivity-tensor').trim() || value('sensitivity-scope'),
        operation, family: value('sensitivity-family') as GuidedFamily, seed: number('sensitivity-seed') },
    }, 'intervention')
    const out = el('sensitivity-result')
    showProfiles(out, [result.before, result.after])
    out.prepend(node('h4', (referenceParent || operation === 'transplant' ? 'Reference-assisted · ' : '') +
      'Changed Q8 weights ' + result.changed), node('p', 'The parent appears first.'))
    sensitivityChild = parseBabelHex(result.hex)
    status('Sensitivity comparison complete.')
  })
  on('export-comparison', async () => {
    const fields = [
      'method',
      'seed',
      'calls',
      'models',
      'tasks',
      'bytes',
      'ms',
      'memory',
      'best',
      'exact',
      'assessment',
      'held',
      'interpolation',
      'extrapolation',
      'fitness',
    ] as const
    const csv =
      [fields.join(','), ...trials.map((t) => fields.map((k) => t[k] ?? '').join(','))].join('\n') + '\n'
    downloadFile('method-comparison.csv', new Blob([csv], { type: 'text/csv' }))
  })
  const paintFeatures = () => {
    const group = value('feature')
    const rows = Object.entries(features).filter(
      ([k]) => k.startsWith(group + '/') || (group === 'model' && k === 'output_entropy')
    )
    const format = (v: number | null) => (v == null ? '—' : v.toPrecision(4))
    el('associations').replaceChildren(
      node('h4', 'Discovery associations'),
      node(
        'p',
        'Any exact match groups models by their greedy answers on this task suite. Correlations describe this sample.'
      ),
      table(
        [
          'Weight feature',
          'Mean',
          'Pearson r with target log P',
          'Mean with any exact',
          'Mean with no exact',
        ],
        rows.map(([k, a]) => [
          k,
          ...[a.mean, a.pearson_with_target_logp, a.mean_any_exact, a.mean_no_exact].map(format),
        ])
      )
    )
  }
  on('cohort', async () => {
    status('Reconstructing candidate weights for this discovery cohort.')
    features = await rpc<Record<string, Association>>({ op: 'cohort', text: saved!.text }, 'associations')
    const groups = new Set(
      Object.keys(features)
        .filter((k) => k.includes('/'))
        .map((k) => k.split('/')[0])
    )
    el<HTMLSelectElement>('feature').replaceChildren(...Array.from(groups, (g) => new Option(g, g)))
    input('feature').value = 'model'
    el('feature-label').hidden = false
    paintFeatures()
    status(
      saved!.imported
        ? 'Weights reconstructed. Imported scores remain unverified.'
        : 'Weight associations calculated.'
    )
  })
  el('feature').onchange = paintFeatures
  for (const op of ['pause', 'resume', 'stop'] as const)
    el(op).onclick = () => {
      if (op === 'stop') {
        stopRequested = true
        controls()
      }
      worker.postMessage({ op })
    }
  el('saved').onchange = () =>
    void action(async () => {
      const entry = await readRun(value('saved'))
      if (!entry) return
      display(entry.text, entry.imported, entry.id)
      status('Opened local experiment.')
    })
  input('import').onchange = () =>
    void action(async () => {
      const file = input('import').files?.[0]
      input('import').value = ''
      if (!file) return
      if (file.size > 64 * 1048576) throw new Error('Research archive exceeds 64 MiB.')
      const text = await rpc<string>({ op: 'import', text: await file.text() }, 'imported')
      const imported = JSON.parse(text) as Archive
      if (imported.assessment) await markTestExposure(imported.generator_version, imported.config.family)
      if (imported.frozen_core?.assessment) await markTestExposure(imported.generator_version, imported.config.frozen_core!.benchmark)
      display(text, true)
      await persist()
      status('Archive imported. Performance claims remain unverified.')
    })
  on('export', async () => {
    downloadFile('library-of-minds-experiment.json', new Blob([saved!.text], { type: 'application/json' }))
  })
  on('save', async () => {
    await persist()
    status('Experiment saved locally.')
  })
  on('open', async () => openResearchModel(parseBabelHex(archive!.winner_hex!)))
  on('download', async () => {
    downloadFile(
      archive!.records[archive!.winner!].id + '.hex',
      new Blob([archive!.winner_hex!], { type: 'text/plain' })
    )
  })
  on('test', async () => {
    if (archive!.config.frozen_core) {
      const seed = number('test-seed')
      const repeated = await markTestExposure(archive!.generator_version, archive!.config.frozen_core.benchmark)
      await frozenAssessment(saved!, seed, 7, repeated || seed === 7281)
      status('Held-out assessment complete.')
      return
    }
    const text = await rpc<string>(
      archive!.config.guided
        ? { op: 'assessGuided', text: saved!.text, comparisons: archive!.config.guided.families.length * 3,
            exploratory: true, seed: number('test-seed') }
        : { op: 'assess', text: saved!.text, rounds: 32, finalists: 1, seed: number('test-seed'),
            exploratory: await markTestExposure(archive!.generator_version, archive!.config.family) },
      'assessed'
    )
    display(text, false, saved!.id)
    await persist()
    status(
      archive!.guided_assessment ? 'Published V2 task banks assessed.' :
        archive!.assessment?.exploratory ? 'Exploratory retest complete.' : 'Independent assessment complete.'
    )
  })
  on('replay', async () => {
    const old = archive!
    if (!old.work.models) throw new Error('The saved search evaluated no models.')
    stopRequested = false
    const starts = new Uint8Array(old.supplied_hex.length * 108288)
    old.supplied_hex.forEach((v, i) => starts.set(parseBabelHex(v), i * 108288))
    const text = await runOne(
      { ...old.config, max_calls: old.work.inference_calls, time_ms: 86400000 },
      starts,
      old.input_lineages
    )
    const actual = JSON.parse(text) as Archive
    const matched =
      actual.records.length === old.records.length &&
      actual.records.every(
        (r, i) =>
          r.id === old.records[i].id &&
          Math.abs((r.score.fitness ?? 0) - (old.records[i].score.fitness ?? 0)) < 1e-10 &&
          Math.abs(r.score.mean_log_probability - old.records[i].score.mean_log_probability) < 1e-10 &&
          r.score.exact_rate === old.records[i].score.exact_rate &&
          sameFrozenMetrics(r.score.frozen_core, old.records[i].score.frozen_core)
      )
    display(text, false)
    await persist()
    status(
      matched
        ? 'Replay matched every candidate identity, likelihood and exact rate.'
        : 'Replay differed from the saved sequence.'
    )
  })
  showModule(moduleName)
  void refreshSaved().catch((e) => error(String(e)))
}
