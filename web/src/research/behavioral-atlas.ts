import { downloadFile, hexBytes, readBabelAddressFile } from '../babel-address'
import type { BabelBytes } from '../babel-address'
import { openResearchModel } from '../babel'
import { listRuns, readRun, storeRun } from './research-storage'
import type { SavedRun } from './research-storage'
import { atlasGroups, atlasMethods } from './atlas-types'
import type {
  AtlasConfig, AtlasGroup, AtlasInspection, AtlasLimits, AtlasMessage, AtlasMethod,
  AtlasRequest, AtlasSuite, AtlasUpdate, AtlasView, SearchOptions,
} from './atlas-types'
import { atlasEl as el, cellLabel, count, mountGrid, paintGrid, renderComparison, renderInspection } from './atlas-view'

const mib = 1024 * 1024
const comparisonMethods: AtlasMethod[] = ['map_elites', 'random_search', 'standard_evolution']
let initialized = false

const field = (id: string) => el<HTMLInputElement>(id)
const value = (id: string) => field(id).value
function number(id: string) {
  const input = field(id)
  if (!input.reportValidity() || !Number.isInteger(input.valueAsNumber)) throw new Error('Check the numeric settings.')
  return input.valueAsNumber
}

function suite(): AtlasSuite {
  return {
    benchmark: value('benchmark') as AtlasSuite['benchmark'],
    seed: number('suite-seed'), rounds: number('rounds'), split: 'discovery', condition: 'base',
  }
}
function limits(): AtlasLimits {
  return { memory_mib: number('memory'), archive_mib: number('archive-limit'), lineage_events: number('lineage') }
}
function options(method: AtlasMethod): SearchOptions {
  return {
    suite: suite(), limits: limits(), budget: number('budget'),
    config: {
      method, scope: value('scope') as AtlasConfig['scope'], initialization_seed: value('root'),
      search_seed: number('seed'), distribution: value('distribution') as AtlasConfig['distribution'],
      initial_population: number('population'), mutation_count: number('changes'), mutation_strength: number('strength'),
    },
  }
}

export function openBehavioralAtlas() {
  if (initialized) return
  initialized = true
  const worker = new Worker(new URL('./atlas-worker.ts', import.meta.url), { type: 'module' })
  const pending = new Map<number, { resolve: (value: never) => void; reject: (error: Error) => void }>()
  let sequence = 0
  let active: AtlasUpdate | undefined
  let localId = ''
  let selection: number | undefined
  let displayedModel = ''
  let inspectionTicket = 0
  let busy = false
  let completionPending = false
  let saved: Omit<SavedRun, 'text'>[] = []
  let comparison: { options: SearchOptions; remaining: AtlasMethod[]; rows: AtlasView[] } | undefined
  const buttons = mountGrid(index => { selection = index; paint() })

  function rpc<T>(request: AtlasRequest): Promise<T> {
    const id = ++sequence
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject })
      worker.postMessage({ ...request, id })
    })
  }
  function showError(reason?: unknown) {
    const error = el('error')
    error.hidden = reason === undefined
    error.textContent = reason instanceof Error ? reason.message : String(reason ?? '')
  }
  function enabled(id: string, value: boolean) {
    el<HTMLButtonElement>(id).disabled = !value
  }
  function currentElite() {
    return selection === undefined ? undefined : active?.view.cells[selection]
  }
  function controls() {
    const phase = active?.phase
    const running = phase === 'running'
    const idle = !busy && !running
    enabled('start', idle)
    enabled('compare', idle)
    enabled('pause', running && !busy)
    enabled('stop', !busy && (running || phase === 'paused'))
    enabled('resume', !busy && phase === 'paused' && !!active?.view.has_budget)
    enabled('open', idle && !!value('saved'))
    enabled('save', idle && !!active)
    enabled('export', idle && !!active)
    field('import').disabled = field('files').disabled = !idle
    enabled('explore', idle && !!currentElite())
    enabled('download-model', idle && !!currentElite())
  }

  function paint() {
    paintGrid(buttons, active?.view, selection, value('color'))
    const elite = currentElite()
    const output = el('selection')
    output.textContent = selection === undefined ? 'Select a cell.' : cellLabel(selection) + (elite
      ? ` · ${count(elite.count)} candidates · ${(elite.quality.primary * 100).toFixed(1)}% best · first seen at ${count(elite.first_logit)} logits · ${elite.improvements} improvements`
      : ' · Empty cell')
    const id = active?.phase === 'running' ? undefined : elite?.elite_id
    if (displayedModel !== (id ?? '')) {
      const ticket = ++inspectionTicket
      displayedModel = id ?? ''
      el('model').replaceChildren()
      if (id) {
        void rpc<AtlasInspection>({ op: 'inspect', modelId: id }).then(model => {
          if (ticket === inspectionTicket) renderInspection(model)
        }).catch(reason => {
          if (ticket === inspectionTicket) { displayedModel = ''; showError(reason) }
        })
      }
    }
    controls()
  }

  function present(update: AtlasUpdate, reset = false) {
    active = update
    if (reset) {
      selection = undefined
      displayedModel = ''
      inspectionTicket += 1
      el('model').replaceChildren()
    }
    if (selection === undefined) {
      const first = Object.keys(update.view.cells)[0]
      if (first !== undefined) selection = Number(first)
    }
    const { phase, view } = update
    const progress = el<HTMLProgressElement>('progress')
    const calls = view.suite.rounds * (view.suite.benchmark === 'character' ? 4 : 24)
    const fitted = view.logit_budget - view.logit_budget % calls
    progress.hidden = phase === 'mapped'
    progress.max = fitted
    progress.value = view.work.logical_calls
    const method = view.config ? atlasMethods[view.config.method] + ' · ' : ''
    const label = { running: 'Running', paused: 'Paused', stopped: 'Stopped', complete: 'Complete', mapped: 'Population map' }[phase]
    el('status').textContent = `${method}${label} · ${count(view.work.logical_calls)} / ${count(fitted)} logical logits`
      + (fitted !== view.logit_budget ? ` · requested ${count(view.logit_budget)}` : '')
    paint()
  }

  function filtered() {
    const list = el<HTMLSelectElement>('saved'), previous = value('saved')
    const group = value('filter-group'), benchmark = value('filter-benchmark'), method = value('filter-method')
    list.replaceChildren(new Option('Choose an atlas', ''))
    for (const entry of saved) {
      if (!entry.atlas || (group && entry.atlas.group !== group)
          || (benchmark && entry.atlas.benchmark !== benchmark) || (method && entry.atlas.method !== method)) continue
      list.add(new Option(entry.title, entry.id))
    }
    const selected = [previous, localId].find(id => Array.from(list.options).some(option => option.value === id))
    list.value = selected ?? ''
    controls()
  }
  async function refresh() {
    saved = (await listRuns()).filter(entry => entry.kind === 'atlas')
    filtered()
  }

  async function persist(text?: string, imported = false) {
    if (!active) return
    const view = active.view
    const budget = number('storage') * mib
    const payload = text ?? await rpc<string>({ op: 'archive' })
    await storeRun({
      kind: 'atlas', id: localId, title: atlasGroups[view.group] + ' · ' + view.suite.benchmark + ' · ' + view.title,
      imported, bytes: new Blob([payload]).size, text: payload,
      atlas: { group: view.group, benchmark: view.suite.benchmark, method: view.config?.method },
    }, budget)
    await refresh()
    const list = el<HTMLSelectElement>('saved')
    if (Array.from(list.options).some(option => option.value === localId)) list.value = localId
  }

  async function start(settings: SearchOptions) {
    const update = await rpc<AtlasUpdate>({ op: 'search', options: settings })
    localId = 'atlas-' + crypto.randomUUID()
    present(update, true)
    present(await rpc<AtlasUpdate>({ op: 'resume' }))
  }
  async function onComplete() {
    const batch = comparison
    if (batch && active) {
      batch.rows.push(active.view)
      renderComparison(batch.rows)
    }
    try {
      await persist()
    } catch (reason) {
      comparison = undefined
      throw reason
    }
    const method = batch?.remaining.shift()
    if (batch && method) await start({ ...batch.options, config: { ...batch.options.config, method } })
    else comparison = undefined
  }

  async function perform(task: () => Promise<void>) {
    if (busy) return
    busy = true
    controls()
    showError()
    try {
      await task()
    } catch (reason) {
      showError(reason)
    } finally {
      busy = false
      controls()
      finishPending()
    }
  }

  function finishPending() {
    if (busy || !completionPending) return
    completionPending = false
    if (active?.phase === 'complete') void perform(onComplete)
  }

  worker.onmessage = ({ data }: MessageEvent<AtlasMessage>) => {
    if ('update' in data) {
      if (data.update.phase === 'complete') completionPending = true
      present(data.update)
      finishPending()
      return
    }
    if (data.id === -1) {
      if (active?.phase === 'running') present({ ...active, phase: 'stopped' })
      comparison = undefined
      showError(data.error)
      return
    }
    const request = pending.get(data.id)
    pending.delete(data.id)
    if (data.error !== undefined) request?.reject(new Error(data.error))
    else request?.resolve(data.value as never)
  }
  worker.onerror = event => {
    if (active?.phase === 'running') present({ ...active, phase: 'stopped' })
    comparison = undefined
    for (const request of pending.values()) request.reject(new Error(event.message))
    pending.clear()
    showError(event.message)
  }

  const on = (id: string, task: () => Promise<void>) => { el(id).onclick = () => void perform(task) }
  on('start', async () => {
    comparison = undefined
    renderComparison([])
    await start(options(value('method') as AtlasMethod))
  })
  on('compare', async () => {
    const settings = options(comparisonMethods[0])
    renderComparison([])
    comparison = { options: settings, remaining: comparisonMethods.slice(1), rows: [] }
    try { await start(settings) } catch (reason) { comparison = undefined; throw reason }
  })
  on('pause', async () => {
    present(await rpc<AtlasUpdate>({ op: 'pause' }))
    await persist()
  })
  on('resume', async () => { present(await rpc<AtlasUpdate>({ op: 'resume' })) })
  on('stop', async () => {
    comparison = undefined
    present(await rpc<AtlasUpdate>({ op: 'stop' }))
    await persist()
  })
  on('save', async () => {
    await persist()
    el('status').textContent += ' · saved locally'
  })
  on('export', async () => {
    downloadFile('behavioral-atlas.json', new Blob([await rpc<string>({ op: 'archive' })], { type: 'application/json' }))
  })
  on('open', async () => {
    const entry = await readRun(value('saved'))
    if (entry?.kind !== 'atlas') throw new Error('Choose a saved atlas.')
    const update = await rpc<AtlasUpdate>({ op: 'restore', text: entry.text })
    comparison = undefined
    localId = entry.id
    present(update, true)
  })
  field('import').onchange = () => void perform(async () => {
    const file = field('import').files?.[0]
    field('import').value = ''
    if (!file) return
    if (file.size > 64 * mib) throw new Error('Atlas archives are limited to 64 MiB.')
    const text = await file.text()
    const update = await rpc<AtlasUpdate>({ op: 'restore', text })
    comparison = undefined
    localId = 'atlas-' + crypto.randomUUID()
    present(update, true)
    await persist(text, true)
  })
  const address = () => rpc<BabelBytes>({ op: 'address', modelId: currentElite()!.elite_id })
  on('explore', async () => { openResearchModel(await address()) })
  on('download-model', async () => {
    const id = currentElite()!.elite_id
    downloadFile(id + '.hex', new Blob([hexBytes(await address())], { type: 'text/plain' }))
  })
  field('files').onchange = () => void perform(async () => {
    const files = Array.from(field('files').files ?? [])
    field('files').value = ''
    if (files.length === 0) return
    const profile = suite()
    const group = value('file-group') as AtlasGroup
    const budget = files.length * profile.rounds * (profile.benchmark === 'character' ? 4 : 24)
    const update = await rpc<AtlasUpdate>({ op: 'mapping', suite: profile, group, title: `${files.length} local Q8 files`, budget, limits: limits() })
    localId = 'atlas-' + crypto.randomUUID()
    comparison = undefined
    present(update, true)
    const failures: string[] = []
    for (const file of files) {
      try {
        const bytes = await readBabelAddressFile(file)
        present(await rpc<AtlasUpdate>({ op: 'add', bytes, name: Array.from(file.name).slice(0, 40).join('') }))
      } catch {
        failures.push(file.name)
      }
    }
    if (active?.view.work.candidates) await persist()
    if (failures.length) throw new Error(`Could not map ${failures.length} file(s), including ${failures[0]}.`)
  })
  field('benchmark').onchange = () => { field('rounds').value = value('benchmark') === 'character' ? '12' : '2' }
  field('color').onchange = paint
  for (const id of ['filter-group', 'filter-benchmark', 'filter-method']) field(id).onchange = filtered
  field('saved').onchange = controls
  paint()
  void refresh().catch(showError)
}
