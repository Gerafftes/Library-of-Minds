import './styles.css'
import { shortLink } from './short-link'
import { addressRoute, adjacentAddress, parseAddress, parseRoute, randomAddress } from './address'
import { babelRoute } from './babel-address'
import { openBabelView } from './babel'
import { clearHeatmap, drawHeatmap } from './heatmap'
import { createPredictions } from './predictions'
import type { MatrixInfo, Reply, Request, Statistics } from './protocol'
import { openSearchView } from './search'

function element<T extends HTMLElement = HTMLElement>(id: string) {
  return document.getElementById(id) as T
}

const address = element<HTMLInputElement>('address')
const prompt = element<HTMLTextAreaElement>('prompt')
const predictions = createPredictions(element('predictions'))
const byteLimit = element<HTMLInputElement>('byte-limit')
const byteLimitValue = element('byte-limit-value')
const utf8 = element<HTMLInputElement>('valid-utf8')
const runButton = element<HTMLButtonElement>('run')
const stopButton = element<HTMLButtonElement>('stop')
const importButton = element<HTMLButtonElement>('import')
const exportButton = element<HTMLButtonElement>('export')
const shareButton = element<HTMLButtonElement>('share')
const fileInput = element<HTMLInputElement>('model-file')
const matrixSelect = element<HTMLSelectElement>('matrix')
const canvas = element<HTMLCanvasElement>('heatmap')
const marker = element('matrix-marker')
const rowInput = element<HTMLInputElement>('matrix-row')
const columnInput = element<HTMLInputElement>('matrix-column')
const errorNotice = element('error')
const explorerLink = element<HTMLAnchorElement>('explorer-link')
const babelLink = element<HTMLAnchorElement>('babel-link')
const searchLink = element<HTMLAnchorElement>('search-link')
const skipLink = document.querySelector<HTMLAnchorElement>('.skip')!
const researchLink = element<HTMLAnchorElement>('research-link')
const infoLink = element<HTMLAnchorElement>('info-link')
const infoTopics = new Map([
  ['#/info', 'info-heading'],
  ['#/info/addresses', 'info-addresses'],
  ['#/info/output', 'info-output'],
  ['#/info/search', 'info-search'],
  ['#/info/research', 'info-research'],
  ['#/info/faq', 'info-faq'],
])
const researchRoute = '#/research'
const searchRoute = '#/search'
const isBabelRoute = (hash: string) => hash === babelRoute() || hash.startsWith(`${babelRoute()}/`)
const worker = new Worker(new URL('./mind-worker.ts', import.meta.url), { type: 'module' })
const decoder = new TextDecoder('utf-8', { ignoreBOM: true })
const maxImportSize = 2 * 1024 * 1024

let sequence = 0
let loaded: { id: number; stats: Statistics } | undefined
let pending: { id: number; address?: string; history: 'replace' | 'push' } | undefined
let running: number | undefined
let stopping = false
let exportRequest: number | undefined
let matrixRequest: number | undefined
let matrix: { info: MatrixInfo; values: Float32Array } | undefined
let output: number[] = []
let lastHash = location.hash

function setting(key: string) {
  try {
    return localStorage.getItem(`mind-v1-${key}`)
  } catch {
    return null
  }
}

function save(key: string, value: string) {
  try {
    localStorage.setItem(`mind-v1-${key}`, value)
  } catch {
    // The explorer works when browser storage is blocked.
  }
}

function send(request: Request, transfer: Transferable[] = []) {
  worker.postMessage(request, transfer)
}

function indicate(message: string) {
  element('notice').textContent = message
}

function showError(message = '') {
  errorNotice.textContent = message
  errorNotice.hidden = !message
}

function syncControls() {
  const available = !!loaded && !pending
  runButton.disabled = !available || running !== undefined
  stopButton.disabled = running === undefined || stopping
  shareButton.disabled = !available
  exportButton.disabled = !available || exportRequest !== undefined
  importButton.disabled = !!pending
  matrixSelect.disabled = !available
  rowInput.disabled = columnInput.disabled = !available || !matrix
}

function stop() {
  if (running === undefined || stopping) return
  stopping = true
  element('run-status').textContent = 'Stopping…'
  send({ type: 'stop', id: running })
  syncControls()
}

function beginLoad(historyAction: 'replace' | 'push', requested?: string) {
  stop()
  const id = ++sequence
  pending = { id, address: requested, history: historyAction }
  exportRequest = undefined
  showError()
  indicate(requested === undefined ? 'Checking model file…' : 'Loading mind…')
  syncControls()
  return id
}

function visit(requested: string, historyAction: 'replace' | 'push') {
  address.value = requested
  address.removeAttribute('aria-invalid')
  if (pending?.address === requested) return
  if (!pending && loaded?.stats.address === requested) {
    setRoute(requested, historyAction)
    showError()
    return
  }
  send({ type: 'load', id: beginLoad(historyAction, requested), address: requested })
}

function setRoute(value: string, action: 'replace' | 'push') {
  explorerLink.href = addressRoute(value)
  if (infoTopics.has(location.hash) || location.hash === researchRoute || location.hash === searchRoute || isBabelRoute(location.hash)) return
  const url = new URL(location.href)
  url.hash = addressRoute(value)
  if (url.hash !== location.hash) {
    if (action === 'push') history.pushState(null, '', url)
    else history.replaceState(null, '', url)
  }
  lastHash = url.hash
}

function applyRoute() {
  const search = location.hash === searchRoute
  const babel = isBabelRoute(location.hash)
  const research = location.hash === researchRoute
  const infoTopic = infoTopics.get(location.hash)
  element('info-view').hidden = !infoTopic
  element('research-view').hidden = !research
  element('explorer-view').hidden = search || babel || research || !!infoTopic
  element('babel-view').hidden = !babel
  element('search-view').hidden = !search
  const current = infoTopic ? infoLink : research ? researchLink : search ? searchLink : babel ? babelLink : explorerLink
  for (const link of [explorerLink, babelLink, searchLink, researchLink, infoLink]) {
    if (link === current) link.setAttribute('aria-current', 'page')
    else link.removeAttribute('aria-current')
  }
  if (infoTopic) {
    skipLink.href = '#info-heading'
    skipLink.textContent = 'Skip to guide'
    if (infoTopic !== 'info-heading') {
      element(infoTopic).focus({ preventScroll: true })
      element(infoTopic).scrollIntoView()
    }
    return
  }
  skipLink.href = research ? '#lab-distribution' : search ? '#search-target' : babel ? '#babel-address' : '#address'
  skipLink.textContent = research ? 'Skip to research settings' : search ? 'Skip to search target' : 'Skip to mind address'
  if (research) {
    void import('./research/research').then(lab => lab.openResearch())
    return
  }
  if (search) {
    openSearchView()
    return
  }
  if (babel) {
    openBabelView(location.hash, loaded?.stats.address ?? setting('address') ?? undefined)
    return
  }

  if (!location.hash) {
    let saved = '0'
    try {
      saved = parseAddress(setting('address') ?? saved)
    } catch {
      // Ignore an invalid saved address.
    }
    visit(saved, 'replace')
    return
  }
  try {
    visit(parseRoute(location.hash), 'replace')
  } catch (error) {
    if (pending && loaded) {
      // Send a new load so a superseded request cannot own the worker's model.
      visit(loaded.stats.address, 'replace')
    } else if (pending) {
      pending = undefined
      address.value = ''
      indicate('')
      syncControls()
    }
    showError(error instanceof Error ? error.message : String(error))
  }
}

function listModel(stats: Statistics) {
  const information: Record<string, number> = {
    parameters: stats.parameter_count,
    blocks: stats.blocks,
    heads: stats.heads,
    embedding: stats.embedding_dim,
    feedforward: stats.feedforward_dim,
    context: stats.context_length,
    vocabulary: stats.vocabulary_size,
  }
  for (const [id, value] of Object.entries(information)) {
    element(id).textContent = value.toLocaleString('en-US')
  }
  element('weight-hash').textContent = stats.weight_hash
  const previous = matrixSelect.value
  matrixSelect.replaceChildren(...stats.matrices.map(({ name }) => new Option(name, name)))
  if (stats.matrices.some(({ name }) => name === previous)) matrixSelect.value = previous
  requestMatrix()
}

function requestMatrix() {
  if (!loaded || pending) return
  matrix = undefined
  marker.hidden = true
  clearHeatmap(canvas)
  element('matrix-size').textContent = 'Loading matrix…'
  element('matrix-value').textContent = '–'
  matrixRequest = ++sequence
  send({ type: 'weights', id: matrixRequest, modelId: loaded.id, name: matrixSelect.value })
  syncControls()
}

function chooseCell(row: number, column: number) {
  if (!matrix) return
  const { info, values } = matrix
  if (!Number.isInteger(row) || !Number.isInteger(column)) return
  row = Math.max(0, Math.min(row, info.rows - 1))
  column = Math.max(0, Math.min(column, info.columns - 1))
  rowInput.value = String(row)
  columnInput.value = String(column)
  element('matrix-value').textContent = values[row * info.columns + column].toPrecision(7)
  marker.style.left = `${100 * (column + 0.5) / info.columns}%`
  marker.style.top = `${100 * (row + 0.5) / info.rows}%`
  marker.hidden = false
}

function drawMatrix(name: string, values: Float32Array) {
  const info = loaded?.stats.matrices.find((entry) => entry.name === name)
  if (!info) return
  matrix = { info, values }
  drawHeatmap(canvas, info, values)
  element('matrix-size').textContent = `${info.rows} rows × ${info.columns} columns`
  rowInput.max = String(info.rows - 1)
  columnInput.max = String(info.columns - 1)
  chooseCell(0, 0)
  syncControls()
}

function hex(value: number) {
  return value.toString(16).padStart(2, '0')
}

function paintOutput(elapsed?: number) {
  const bytes = Uint8Array.from(output)
  const count = bytes.length
  if (!count) predictions.reset()
  const decoded = decoder.decode(bytes).replace(/[\p{Cc}\p{Cf}]/gu, (character) => {
    if (character === '\n' || character === '\t') return character
    return `\\u{${character.codePointAt(0)?.toString(16)}}`
  })
  const escaped = Array.from(bytes, (byte) => {
    if (byte === 0x5c) return '\\\\'
    return byte >= 0x20 && byte < 0x7f ? String.fromCharCode(byte) : `\\x${hex(byte)}`
  }).join('')
  element('decoded').textContent = decoded || '–'
  element('escaped').textContent = escaped || '–'
  element('raw-hex').textContent = output.map(hex).join(' ') || '–'
  element('byte-count').textContent = `${count} ${count === 1 ? 'byte' : 'bytes'}`
  const duration = element('duration')
  duration.dataset.ms = elapsed === undefined ? '' : String(elapsed)
  duration.textContent = elapsed === undefined ? '– ms' : `${Math.round(elapsed)} ms`
  const rate = elapsed && count ? count * 1000 / elapsed : undefined
  element('throughput').textContent = rate === undefined ? '– B/s' : `${Math.round(rate).toLocaleString('en-US')} B/s`
}

function download(bytes: Uint8Array<ArrayBuffer>) {
  if (!loaded) return
  const url = URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `mind-${BigInt(loaded.stats.address).toString(16).padStart(16, '0')}.safetensors`
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
  indicate('Model exported.')
}

function loadFailed(message: string) {
  pending = undefined
  if (loaded) {
    address.value = loaded.stats.address
    setRoute(loaded.stats.address, 'replace')
  }
  indicate('')
  showError(message)
  syncControls()
  if (loaded && !matrix) requestMatrix()
}

function receivedError(reply: Extract<Reply, { type: 'error' }>) {
  if (pending?.id === reply.id) {
    loadFailed(reply.message)
  } else if (reply.id === running) {
    running = undefined
    stopping = false
    element('run-status').textContent = 'Run failed'
    showError(reply.message)
    syncControls()
  } else if (reply.id === exportRequest) {
    exportRequest = undefined
    showError(reply.message)
    syncControls()
  } else if (!pending && reply.id === matrixRequest) {
    element('matrix-size').textContent = 'Matrix unavailable'
    showError(reply.message)
  }
}

worker.addEventListener('message', ({ data: reply }: MessageEvent<Reply>) => {
  switch (reply.type) {
    case 'model':
      if (pending?.id !== reply.id) break
      loaded = { id: reply.id, stats: reply.stats }
      address.value = reply.stats.address
      setRoute(reply.stats.address, pending.history)
      save('address', reply.stats.address)
      indicate(pending.address === undefined ? 'Model imported.' : '')
      pending = undefined
      running = undefined
      stopping = false
      output = []
      paintOutput()
      element('run-status').textContent = 'Ready'
      listModel(reply.stats)
      syncControls()
      break
    case 'progress':
      if (reply.id !== running) break
      output.push(...reply.bytes)
      predictions.append(reply.bytes, reply.logits)
      paintOutput(reply.elapsed)
      break
    case 'finished':
      if (reply.id !== running) break
      running = undefined
      stopping = false
      paintOutput(reply.elapsed)
      element('run-status').textContent = reply.stopped ? 'Stopped' : 'Complete'
      syncControls()
      break
    case 'weights':
      if (pending || reply.id !== matrixRequest) break
      try {
        drawMatrix(reply.name, reply.values)
      } catch (error) {
        showError(error instanceof Error ? error.message : String(error))
      }
      break
    case 'export':
      if (reply.id !== exportRequest) break
      exportRequest = undefined
      download(reply.bytes)
      syncControls()
      break
    case 'error':
      receivedError(reply)
      break
  }
})

worker.addEventListener('error', () => {
  loaded = undefined
  running = undefined
  matrix = undefined
  exportRequest = undefined
  element('run-status').textContent = 'Engine unavailable'
  loadFailed('The browser could not load the model engine.')
})

element<HTMLFormElement>('visit-form').addEventListener('submit', (event) => {
  event.preventDefault()
  try {
    visit(parseAddress(address.value), 'push')
  } catch (error) {
    address.setAttribute('aria-invalid', 'true')
    showError(error instanceof Error ? error.message : String(error))
    address.focus()
  }
})
address.addEventListener('input', () => address.removeAttribute('aria-invalid'))

for (const [id, offset] of [['previous', -1n], ['next', 1n]] as const) {
  element(id).addEventListener('click', () => {
    const current = pending?.address ?? loaded?.stats.address ?? '0'
    visit(adjacentAddress(current, offset), 'push')
  })
}
element('random').addEventListener('click', () => visit(randomAddress(), 'push'))
window.addEventListener('hashchange', () => {
  if (location.hash === lastHash) return
  lastHash = location.hash
  applyRoute()
})
skipLink.addEventListener('click', (event) => {
  event.preventDefault()
  const destination = element(skipLink.hash.slice(1))
  destination.focus()
})

element<HTMLFormElement>('run-form').addEventListener('submit', (event) => {
  event.preventDefault()
  if (!loaded || pending || running !== undefined) return
  save('byte-limit', byteLimit.value)
  save('utf8', String(utf8.checked))
  output = []
  paintOutput()
  indicate('')
  showError()
  running = ++sequence
  element('run-status').textContent = 'Running…'
  send({
    type: 'run',
    id: running,
    modelId: loaded.id,
    prompt: prompt.value,
    byteLimit: byteLimit.valueAsNumber,
    validUtf8: utf8.checked,
  })
  syncControls()
})

function showByteLimit() {
  const min = Number(byteLimit.min)
  const max = Number(byteLimit.max)
  const fraction = (byteLimit.valueAsNumber - min) / (max - min)
  byteLimitValue.textContent = byteLimit.value
  byteLimit.parentElement?.style.setProperty('--range-progress', `${fraction * 100}%`)
}

byteLimit.addEventListener('input', showByteLimit)
stopButton.addEventListener('click', stop)

matrixSelect.addEventListener('change', requestMatrix)
for (const field of [rowInput, columnInput]) {
  field.addEventListener('change', () => chooseCell(rowInput.valueAsNumber, columnInput.valueAsNumber))
}
function locateCell(event: PointerEvent) {
  if (!matrix || pending) return
  const rect = canvas.getBoundingClientRect()
  chooseCell(
    Math.floor((event.clientY - rect.top) / rect.height * matrix.info.rows),
    Math.floor((event.clientX - rect.left) / rect.width * matrix.info.columns),
  )
}
canvas.addEventListener('pointermove', (event) => {
  if (event.pointerType === 'mouse') locateCell(event)
})
canvas.addEventListener('pointerdown', locateCell)

exportButton.addEventListener('click', () => {
  if (!loaded || pending) return
  exportRequest = ++sequence
  indicate('')
  showError()
  send({ type: 'export', id: exportRequest, modelId: loaded.id })
  syncControls()
})

importButton.addEventListener('click', () => fileInput.click())
fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0]
  fileInput.value = ''
  if (!file || pending) return
  if (file.size > maxImportSize) {
    showError('Choose a Library of Minds V1 Safetensors file smaller than 2 MiB.')
    return
  }
  const id = beginLoad('push')
  const isCurrentImport = () => pending?.id === id
  try {
    const bytes = new Uint8Array(await file.arrayBuffer())
    if (!isCurrentImport()) return
    send({ type: 'import', id, bytes }, [bytes.buffer])
  } catch {
    if (isCurrentImport()) loadFailed('The selected file could not be read.')
  }
})

shareButton.addEventListener('click', async () => {
  if (!loaded || pending) return
  const id = loaded.id
  const url = new URL(location.href)
  url.hash = addressRoute(loaded.stats.address)
  const link = url.origin === 'https://gerafftes.github.io' ? shortLink(url.href) : url.href
  showError()
  try {
    await navigator.clipboard.writeText(link)
    if (loaded?.id === id && !pending) indicate('Mind link copied.')
  } catch {
    if (loaded?.id !== id || pending) return
    const input = element<HTMLInputElement>('share-url')
    input.value = link
    element<HTMLDialogElement>('share-dialog').showModal()
    input.focus()
    input.select()
  }
})

const savedLimit = Number(setting('byte-limit'))
if (Number.isInteger(savedLimit) && savedLimit >= 1 && savedLimit <= 128) {
  byteLimit.value = String(savedLimit)
}
showByteLimit()
utf8.checked = setting('utf8') === 'true'
applyRoute()
