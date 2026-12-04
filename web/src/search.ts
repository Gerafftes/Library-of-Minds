import './search.css'
import { addressRoute, parseAddress } from './address'
import { isActive } from './search-protocol'
import type { SearchConfig, SearchRequest, SearchResult, SearchSnapshot } from './search-protocol'
import { asSaved, importSearch, listSearches, maxTargetBytes, newSearch, readSearch, saveSearch, targetSize } from './search-storage'
import type { SavedSearch, SearchArchive } from './search-storage'

function element<T extends HTMLElement = HTMLElement>(id: string) {
  return document.getElementById(`search-${id}`) as T
}

const form = element<HTMLFormElement>('form')
const settings = element<HTMLFieldSetElement>('settings')
const prompt = element<HTMLTextAreaElement>('prompt')
const target = element<HTMLTextAreaElement>('target')
const strategy = element<HTMLSelectElement>('strategy')
const mode = element<HTMLSelectElement>('mode')
const address = element<HTMLInputElement>('address')
const budget = element<HTMLInputElement>('budget')
const timeLimit = element<HTMLInputElement>('time-limit')
const maxResults = element<HTMLInputElement>('max-results')
const status = element('status')
const startButton = element<HTMLButtonElement>('start')
const pauseButton = element<HTMLButtonElement>('pause')
const resumeButton = element<HTMLButtonElement>('resume')
const stopButton = element<HTMLButtonElement>('stop')
const exportButton = element<HTMLButtonElement>('export')
const importButton = element<HTMLButtonElement>('import')
const input = element<HTMLInputElement>('file')
const history = element<HTMLSelectElement>('history')
const list = element<HTMLOListElement>('results-list')
const more = element<HTMLButtonElement>('more')
const formatter = new Intl.NumberFormat('en-US')
const dateFormatter = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' })
const pageSize = 25
const throughputWindowMs = 3000

const runs = new Map<string, SavedSearch>()
const unsaved = new Map<string, SearchArchive>()
const throughputSamples: { checked: number; activeTimeMs: number }[] = []
let worker: Worker | undefined
let active: SearchArchive | undefined
let selected: SearchArchive | undefined
let activeCheckpoint: SearchArchive | undefined
let pending: 'pause' | 'resume' | 'stop' | undefined
let selectedId = ''
let shownPositions: number[] = []
let visibleResults = pageSize
let opened = false

function errorNotice(message = '', id = 'error') {
  const notice = element(id)
  notice.textContent = message
  notice.hidden = !message
}

function storageNotice(message: string) {
  const notice = element('storage')
  if (notice.textContent !== message) notice.textContent = message
}

function statusLabel(run: SavedSearch) {
  switch (run.progress.status) {
    case 'running': return 'Searching…'
    case 'paused': return 'Paused'
    case 'completed': return 'Completed'
    case 'exhausted': return 'Sequential addresses exhausted'
    case 'stopped':
      switch (run.stop_reason) {
        case 'time-limit': return 'Time limit reached'
        case 'interrupted': return 'Partial results'
        case 'error': return 'Search error'
        default: return 'Stopped'
      }
  }
}

function paintControls() {
  settings.disabled = startButton.disabled = active !== undefined
  pauseButton.disabled = active?.progress.status !== 'running' || !!pending
  resumeButton.disabled = active?.progress.status !== 'paused' || !!pending
  stopButton.disabled = !active || !isActive(active.progress) || pending === 'stop'
  exportButton.disabled = selected === undefined
}

function duration(milliseconds: number) {
  const seconds = milliseconds / 1000
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${Math.floor(seconds % 60)} s`
  return `${formatter.format(Math.floor(seconds / 3600))} h ${Math.floor(seconds / 60) % 60} min`
}

function score(value: number | null) {
  return value === null ? '–' : value.toFixed(4)
}

function sampleThroughput(checked: number, activeTimeMs: number) {
  const last = throughputSamples.at(-1)
  if (last && activeTimeMs <= last.activeTimeMs) return
  throughputSamples.push({ checked, activeTimeMs })
  const cutoff = activeTimeMs - throughputWindowMs
  while (throughputSamples.length > 1 && throughputSamples[1].activeTimeMs <= cutoff) {
    throughputSamples.shift()
  }
}

function paintProgress() {
  const run = active ?? selected
  if (!run) return
  const { config, progress, active_time_ms } = run
  const saving = run === active && !isActive(progress)
  const label = saving ? 'Saving results…' : pending === 'stop' ? 'Stopping…' : statusLabel(run)
  if (!saving) status.dataset.status = progress.status
  if (status.textContent !== label) status.textContent = label
  const bar = element<HTMLProgressElement>('progress')
  bar.max = config.budget
  bar.value = progress.checked
  const baseline = run === active && isActive(progress) ? throughputSamples[0] : undefined
  const elapsed = active_time_ms - (baseline?.activeTimeMs ?? 0)
  const checked = progress.checked - (baseline?.checked ?? 0)
  const rate = elapsed > 0 && checked > 0 ? 1000 * checked / elapsed : null
  const timeRemaining = config.time_limit_ms === null ? Infinity : Math.max(0, config.time_limit_ms - active_time_ms)
  const candidatesLeft = config.strategy === 'sequential'
    ? Math.min(progress.remaining, Number((1n << 64n) - BigInt(config.address) - BigInt(progress.checked)))
    : progress.remaining
  const candidateEta = rate === null ? Infinity : 1000 * candidatesLeft / rate
  const eta = Math.min(candidateEta, timeRemaining)
  element('checked').textContent = formatter.format(progress.checked)
  element('remaining').textContent = formatter.format(progress.remaining)
  element('throughput').textContent = rate === null ? '–' : `${formatter.format(rate)} / s`
  element('active-time').textContent = duration(active_time_ms)
  element('matches').textContent = formatter.format(progress.exact_matches)
  element('best-score').textContent = score(progress.best_score)
  element('eta').textContent = isActive(progress) && Number.isFinite(eta) ? duration(eta) : '–'
}

function resultRow(result: SearchResult) {
  const row = document.createElement('li')
  row.className = 'search-result'
  row.dataset.position = String(result.position)
  row.dataset.address = result.address
  const header = document.createElement('div')
  header.className = 'search-result-header'
  const link = document.createElement('a')
  link.href = addressRoute(result.address)
  link.textContent = result.address
  link.setAttribute('aria-label', `Open mind ${result.address} in Explorer`)
  const evidence = document.createElement('span')
  evidence.className = 'hint'
  const facts = [`Candidate ${formatter.format(result.position)}`]
  if (result.exact_match) facts.push('Exact match')
  if (result.mean_log_probability !== null) facts.push(`Mean log probability ${score(result.mean_log_probability)}`)
  header.append(link, evidence)
  evidence.textContent = facts.join(' · ')

  const details = document.createElement('details')
  details.className = 'search-result-details'
  const summary = document.createElement('summary')
  summary.textContent = 'Candidate details'
  details.append(summary)
  details.addEventListener('toggle', () => {
    if (!details.open || details.childElementCount > 1) return
    const data = document.createElement('dl')
    const values: Record<string, string> = {
      'Weight hash (SHA-256)': result.weight_hash,
      'Generated bytes (hex)': result.generated_bytes.map((byte) => byte.toString(16).padStart(2, '0')).join(' '),
      'Candidate duration': `${formatter.format(Math.round(result.duration_ms))} ms`,
    }
    if (result.total_log_probability !== null) values['Total log probability'] = score(result.total_log_probability)
    for (const [label, value] of Object.entries(values)) {
      const name = document.createElement('dt')
      const content = document.createElement('dd')
      name.textContent = label
      content.textContent = value
      data.append(name, content)
    }
    details.append(data)
  })
  row.append(header, details)
  return row
}

function paintResults() {
  const summary = element('result-summary')
  if (selected) {
    const { config, results, source } = selected
    const modeLabel = config.mode === 'exact' ? 'Exact' : 'Probability'
    const strategyLabel = config.strategy === 'random' ? 'Random' : 'Sequential'
    const count = `${formatter.format(results.length)} retained`
    const details = [modeLabel, strategyLabel, count]
    if (source === 'imported') details.push('Imported')
    if (results.length === 0 && !isActive(selected.progress)) details.push('No results found')
    summary.textContent = details.join(' · ')
    summary.dataset.source = source
  } else {
    summary.textContent = selectedId ? 'Loading saved results…' : 'Run a search or import its results.'
    delete summary.dataset.source
  }

  const results = selected?.results.slice(0, visibleResults) ?? []
  if (results.length !== shownPositions.length || results.some((result, index) => result.position !== shownPositions[index])) {
    const rows = new Map(Array.from(list.children, (row) => [Number((row as HTMLElement).dataset.position), row]))
    list.replaceChildren(...results.map((result) => rows.get(result.position) ?? resultRow(result)))
    shownPositions = results.map((result) => result.position)
  }
  list.hidden = results.length === 0
  more.hidden = (selected?.results.length ?? 0) <= visibleResults
}

function display(run: SearchArchive | undefined) {
  selected = run
  paintControls()
  paintProgress()
  paintResults()
}

function paintHistory() {
  const records = [...runs.values()].sort((a, b) => b.updated_at.localeCompare(a.updated_at))
  history.disabled = records.length === 0
  history.replaceChildren(...records.map((run) => {
    const date = dateFormatter.format(new Date(run.started_at))
    const mode = run.config.mode === 'exact' ? 'Exact' : 'Probability'
    const label = `${date} · ${mode} · ${run.source === 'imported' ? 'Imported' : statusLabel(run)}`
    return new Option(label, run.id)
  }))
  if (records.length === 0) history.add(new Option('No saved runs', ''))
  history.value = selectedId
}

function remember({ results: _results, ...run }: SearchArchive) {
  runs.set(run.id, run)
}

async function selectRun(id: string) {
  if (selectedId !== id) {
    list.replaceChildren()
    shownPositions = []
    visibleResults = pageSize
  }
  selectedId = id
  history.value = id
  const cached = activeCheckpoint?.id === id ? activeCheckpoint : unsaved.get(id)
  if (cached) {
    display(cached)
    return
  }
  display(undefined)
  try {
    const run = await readSearch(id)
    if (selectedId === id) display(run)
  } catch {
    if (selectedId === id) storageNotice('Saved search results could not be opened.')
  }
}

async function persist(run: SearchArchive) {
  try {
    await saveSearch(run)
    unsaved.delete(run.id)
    return true
  } catch {
    unsaved.set(run.id, run)
    storageNotice('Browser storage is unavailable. Export Results keeps a copy.')
    return false
  }
}

async function finish(run: SearchArchive) {
  activeCheckpoint = run
  remember(run)
  paintHistory()
  if (selectedId === run.id) display(run)
  else {
    paintControls()
    paintProgress()
  }
  await persist(run)
  active = undefined
  activeCheckpoint = undefined
  paintControls()
  paintProgress()
}

function onSnapshot(snapshot: SearchSnapshot) {
  const run = active
  if (!run || run.id !== snapshot.id || !isActive(run.progress)) return
  sampleThroughput(snapshot.progress.checked, snapshot.active_time_ms)
  if (snapshot.wasm_bytes !== undefined) element('checked').dataset.wasmBytes = String(snapshot.wasm_bytes)
  const previousStatus = run.progress.status
  active = {
    ...run,
    updated_at: new Date().toISOString(),
    progress: snapshot.progress,
    active_time_ms: snapshot.active_time_ms,
    stop_reason: snapshot.stop_reason,
    results: snapshot.results ?? run.results,
  }
  if (!isActive(active.progress)) {
    pending = undefined
    if (snapshot.error) errorNotice(snapshot.error)
    void finish(active)
    return
  }

  if (pending === 'pause' && active.progress.status === 'paused' || pending === 'resume' && active.progress.status === 'running') {
    pending = undefined
  }
  if (snapshot.results !== undefined || previousStatus !== active.progress.status) {
    activeCheckpoint = active
    remember(active)
    if (previousStatus !== active.progress.status) paintHistory()
    if (selectedId === run.id) display(active)
    void persist(active)
  }
  paintControls()
  paintProgress()
}

function searchWorker() {
  if (worker) return worker
  const candidate = new Worker(new URL('./search-worker.ts', import.meta.url), { type: 'module' })
  candidate.addEventListener('message', ({ data }: MessageEvent<SearchSnapshot>) => onSnapshot(data))
  candidate.addEventListener('error', () => {
    worker = undefined
    candidate.terminate()
    if (!active) return
    onSnapshot({
      id: active.id,
      progress: { ...active.progress, status: 'stopped' },
      active_time_ms: active.active_time_ms,
      stop_reason: 'error',
      error: 'The browser could not load the search engine.',
    })
  })
  return worker = candidate
}

function control(type: 'pause' | 'resume' | 'stop') {
  if (!worker || !active) return
  pending = type
  const request: SearchRequest = { type, id: active.id }
  worker.postMessage(request)
  paintControls()
  paintProgress()
}

function paintTargetSize() {
  const bytes = targetSize(target.value)
  element('target-count').textContent = `${formatter.format(bytes)} / 1,024 UTF-8 bytes`
  target.setCustomValidity(bytes > maxTargetBytes ? 'Use at most 1,024 UTF-8 bytes.' : '')
  if (bytes > maxTargetBytes) target.setAttribute('aria-invalid', 'true')
  else target.removeAttribute('aria-invalid')
}

form.addEventListener('submit', (event) => {
  event.preventDefault()
  if (active) return
  errorNotice()
  let canonicalAddress: string
  try {
    canonicalAddress = parseAddress(address.value)
  } catch (error) {
    errorNotice(error instanceof Error ? error.message : String(error))
    address.setAttribute('aria-invalid', 'true')
    address.focus()
    return
  }
  const timeLimitMs = timeLimit.value === '' ? null : Math.round(timeLimit.valueAsNumber * 1000)
  if (timeLimitMs !== null && (!Number.isSafeInteger(timeLimitMs) || timeLimitMs < 1)) {
    errorNotice('Enter a positive time limit in seconds.')
    timeLimit.focus()
    return
  }
  try {
    const config: SearchConfig = {
      prompt: prompt.value,
      target: target.value,
      strategy: strategy.value === 'sequential' ? 'sequential' : 'random',
      mode: mode.value === 'probability' ? 'probability' : 'exact',
      address: canonicalAddress,
      budget: budget.valueAsNumber,
      max_results: maxResults.valueAsNumber,
      time_limit_ms: timeLimitMs,
    }
    const run = newSearch(config)
    const request: SearchRequest = { type: 'start', id: run.id, config }
    searchWorker().postMessage(request)
    address.value = canonicalAddress
    delete element('checked').dataset.wasmBytes
    throughputSamples.length = 0
    sampleThroughput(0, 0)
    active = activeCheckpoint = run
    remember(run)
    paintHistory()
    void selectRun(run.id)
    void persist(run)
  } catch (error) {
    errorNotice(error instanceof Error ? error.message : String(error))
  }
})

target.addEventListener('input', paintTargetSize)
strategy.addEventListener('change', () => {
  element('address-label').textContent = strategy.value === 'random' ? 'Search seed' : 'Start address'
})
mode.addEventListener('change', () => {
  element('mode-help').textContent = mode.value === 'exact'
    ? 'Check whether the greedy output matches the target within the same byte budget.'
    : 'Rank by mean log probability per target byte. Greedy output is generated separately.'
})
address.addEventListener('input', () => address.removeAttribute('aria-invalid'))
pauseButton.addEventListener('click', () => control('pause'))
resumeButton.addEventListener('click', () => control('resume'))
stopButton.addEventListener('click', () => control('stop'))
history.addEventListener('change', () => void selectRun(history.value))
more.addEventListener('click', () => {
  visibleResults += pageSize
  paintResults()
})

exportButton.addEventListener('click', () => {
  if (!selected) return
  const url = URL.createObjectURL(new Blob([JSON.stringify(selected)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `mind-search-${selected.id}.json`
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
})

importButton.addEventListener('click', () => input.click())
input.addEventListener('change', async () => {
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  importButton.disabled = true
  errorNotice('', 'import-error')
  try {
    const run = importSearch(JSON.parse(await file.text()))
    unsaved.set(run.id, run)
    remember(run)
    paintHistory()
    await selectRun(run.id)
    if (await persist(run)) storageNotice('Search results imported.')
  } catch {
    errorNotice('Choose a valid V1 Library of Minds search results file.', 'import-error')
  } finally {
    importButton.disabled = false
  }
})

export function openSearchView() {
  if (opened) return
  opened = true
  paintTargetSize()
  void listSearches().then((saved) => {
    for (const run of saved) {
      if (!runs.has(run.id)) runs.set(run.id, asSaved(run))
    }
    paintHistory()
    if (!selectedId && history.options[0]?.value) void selectRun(history.options[0].value)
  }).catch(() => storageNotice('Saved search results are unavailable in this browser.'))
}
