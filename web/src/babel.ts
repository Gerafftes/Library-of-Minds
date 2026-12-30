import './babel.css'
import { parseAddress } from './address'
import { babelRoute, downloadFile, hexBytes, isBabelId, parseBabelHex, readBabelAddressFile } from './babel-address'
import type { BabelBytes } from './babel-address'
import type { BabelComparison, BabelLoad, BabelMetadata, BabelReply, BabelRequest } from './babel-protocol'
import { clearHeatmap, drawHeatmap } from './heatmap'
import { createPredictions } from './predictions'
import type { MatrixInfo } from './protocol'
import { chooseBabelSearch } from './search'
import { readBabelAddress } from './search-storage'

function element<T extends HTMLElement = HTMLElement>(id: string) {
  return document.getElementById(`babel-${id}`) as T
}

const addressInput = element<HTMLTextAreaElement>('address')
const seedInput = element<HTMLInputElement>('seed')
const sourceInput = element<HTMLInputElement>('v1-address')
const fileInput = element<HTMLInputElement>('file')
const prompt = element<HTMLTextAreaElement>('prompt')
const predictions = createPredictions(element('predictions'))
const limit = element<HTMLInputElement>('byte-limit')
const matrixSelect = element<HTMLSelectElement>('matrix')
const weightFormat = element<HTMLSelectElement>('weight-format')
const canvas = element<HTMLCanvasElement>('heatmap')
const histogramCanvas = element<HTMLCanvasElement>('histogram')
const rowInput = element<HTMLInputElement>('matrix-row')
const columnInput = element<HTMLInputElement>('matrix-column')
const marker = element('matrix-marker')
const decoder = new TextDecoder('utf-8', { ignoreBOM: true })
const formatter = new Intl.NumberFormat('en-US')

let worker: Worker | undefined
let sequence = 0
let pending: { id: number; route?: string; posted?: boolean } | undefined
let model: { id: number; metadata: BabelMetadata; address: BabelBytes } | undefined
let exportId: number | undefined
let compareId: number | undefined
let matrixId: number | undefined
let runId: number | undefined
let stopping = false
let currentMatrix: { info: MatrixInfo; values: Float32Array } | undefined
let output: number[] = []
let defaultSourceSet = false

function notice(message = '') {
  element('notice').textContent = message
}

function errorNotice(message = '') {
  element('error').textContent = message
  element('error').hidden = !message
}

function report(error: unknown) {
  errorNotice(error instanceof Error ? error.message : String(error))
}

function toggle(id: string, disabled: boolean) {
  element<HTMLButtonElement>(id).disabled = disabled
}

function syncControls() {
  const available = !!model && !pending
  for (const id of ['previous', 'next', 'matrix', 'weight-format']) toggle(id, !available)
  for (const id of ['random', 'seeded', 'visit', 'import', 'convert']) toggle(id, !!pending && !pending.route)
  toggle('run', !available || runId !== undefined)
  toggle('stop', !available || runId === undefined || stopping)
  toggle('compare', !available || compareId !== undefined)
  for (const id of ['export', 'export-hex']) toggle(id, !available || exportId !== undefined)
  rowInput.disabled = columnInput.disabled = !available || !currentMatrix
}

function paintOutput() {
  if (!output.length) predictions.reset()
  const decoded = decoder.decode(Uint8Array.from(output)).replace(/[\p{Cc}\p{Cf}]/gu, (character) => {
    if (character === '\n' || character === '\t') return character
    return `\\u{${character.codePointAt(0)?.toString(16)}}`
  })
  element('decoded').textContent = decoded || '–'
  element('raw-hex').textContent = hexBytes(output, ' ') || '–'
  element('byte-count').textContent = `${output.length} ${output.length === 1 ? 'byte' : 'bytes'}`
}

function clearMatrix() {
  clearHeatmap(canvas)
  currentMatrix = undefined
  marker.hidden = true
  element('matrix-size').textContent = '–'
  element('matrix-value').textContent = '–'
}

function requestMatrix() {
  if (!model || pending) return
  clearMatrix()
  element('matrix-size').textContent = 'Loading matrix…'
  matrixId = ++sequence
  send({ type: 'weights', id: matrixId, modelId: model.id, name: matrixSelect.value, q8: weightFormat.value === 'q8' })
  syncControls()
}

function chooseCell(row: number, column: number) {
  if (!currentMatrix || !Number.isInteger(row) || !Number.isInteger(column)) return
  const { info, values } = currentMatrix
  row = Math.max(0, Math.min(row, info.rows - 1))
  column = Math.max(0, Math.min(column, info.columns - 1))
  rowInput.value = String(row)
  columnInput.value = String(column)
  const value = values[row * info.columns + column]
  element('matrix-value').textContent = weightFormat.value === 'q8' ? String(value) : value.toPrecision(7)
  marker.style.left = `${100 * (column + 0.5) / info.columns}%`
  marker.style.top = `${100 * (row + 0.5) / info.rows}%`
  marker.hidden = false
}

function drawMatrix(name: string, values: Float32Array) {
  const info = model?.metadata.matrices.find((entry) => entry.name === name)
  if (!info) return
  drawHeatmap(canvas, info, values)
  currentMatrix = { info, values }
  element('matrix-size').textContent = `${info.rows} rows × ${info.columns} columns`
  rowInput.max = String(info.rows - 1)
  columnInput.max = String(info.columns - 1)
  chooseCell(0, 0)
}

function paintHistogram(counts?: Uint32Array) {
  const context = histogramCanvas.getContext('2d')
  if (!context) return
  const { width, height } = histogramCanvas
  context.clearRect(0, 0, width, height)
  element('histogram-count').textContent = ''
  if (!counts) return
  const peak = Math.max(...counts)
  const barWidth = width / counts.length
  context.fillStyle = getComputedStyle(histogramCanvas).getPropertyValue('--text')
  counts.forEach((count, index) => {
    const barHeight = count / peak * height
    context.fillRect(index * barWidth, height - barHeight, barWidth, barHeight)
  })
  const total = counts.reduce((sum, count) => sum + count, 0)
  element('histogram-count').textContent = `· ${formatter.format(total)} weights`
  histogramCanvas.setAttribute('aria-label', `Histogram of ${formatter.format(total)} signed Q8 weights. Peak bucket ${formatter.format(peak)}.`)
}

function paintConversion(conversion?: BabelMetadata['conversion']) {
  element('conversion').hidden = !conversion
  element('comparison').hidden = true
  if (!conversion) return
  element('conversion-source').textContent = conversion.source_address
  element('conversion-mae').textContent = conversion.mae.toPrecision(6)
  element('conversion-rmse').textContent = conversion.rmse.toPrecision(6)
  element('conversion-max').textContent = conversion.max_abs_error.toPrecision(6)
  element('conversion-saturation').textContent = formatter.format(conversion.saturated)
}

function paintComparison(comparison: BabelComparison) {
  element('logit-mae').textContent = comparison.logit_mae.toPrecision(6)
  element('logit-rmse').textContent = comparison.logit_rmse.toPrecision(6)
  element('logit-max').textContent = comparison.logit_max_abs_error.toPrecision(6)
  element('matching-prefix').textContent = String(comparison.matching_prefix_bytes)
  element('matching-bytes').textContent = String(comparison.matching_bytes)
  element('original-output').textContent = hexBytes(comparison.original_bytes, ' ')
  element('converted-output').textContent = hexBytes(comparison.converted_bytes, ' ')
  element('comparison').hidden = false
}

function paintModel(metadata?: BabelMetadata, histogram?: Uint32Array) {
  const fields: Record<string, string> = {
    'model-id': metadata?.model_id ?? '–',
    'weight-hash': metadata?.weight_hash ?? '–',
    'address-prefix': metadata?.address_preview ?? '–',
  }
  if (metadata) {
    const count = metadata.parameter_count
    fields.version = metadata.address_version
    fields.space = `256^${count} = 2^${8 * count} models`
    fields['address-size'] = `${formatter.format(metadata.address_bytes)} bytes`
    fields.parameters = formatter.format(count)
    fields['theoretical-size'] = `${formatter.format(4 * count)} bytes`
  }
  for (const [id, value] of Object.entries(fields)) element(id).textContent = value
  const previous = matrixSelect.value
  matrixSelect.replaceChildren(...(metadata?.matrices.map(({ name }) => new Option(name, name)) ?? [new Option('Load a mind')]))
  if (metadata?.matrices.some(({ name }) => name === previous)) matrixSelect.value = previous
  clearMatrix()
  paintHistogram(histogram)
  paintConversion(metadata?.conversion)
  output = []
  paintOutput()
  element('run-status').textContent = metadata ? 'Ready' : 'Ready after loading'
  if (metadata) requestMatrix()
}

function receive(reply: BabelReply) {
  switch (reply.type) {
    case 'model':
      if (pending?.id !== reply.id) return
      if (pending.route && pending.route !== reply.metadata.model_id) {
        loadFailed('The saved address does not match this Babel model ID.')
        return
      }
      model = { id: reply.id, metadata: reply.metadata, address: reply.address }
      pending = undefined
      addressInput.value = ''
      notice()
      paintModel(reply.metadata, reply.histogram)
      break
    case 'weights':
      if (pending || reply.id !== matrixId) return
      drawMatrix(reply.name, reply.values)
      break
    case 'progress':
      if (reply.id !== runId) return
      output.push(...reply.bytes)
      predictions.append(reply.bytes, reply.logits)
      paintOutput()
      break
    case 'finished':
      if (reply.id !== runId) return
      runId = undefined
      stopping = false
      element('run-status').textContent = reply.stopped ? 'Stopped' : 'Complete'
      break
    case 'compare':
      if (reply.id !== compareId) return
      compareId = undefined
      paintComparison(reply.comparison)
      break
    case 'export':
      if (reply.id !== exportId || !model) return
      exportId = undefined
      downloadFile(`mind-${model.metadata.model_id}.${reply.format}`, new Blob([reply.bytes], {
        type: reply.format === 'babel' ? 'application/octet-stream' : 'text/plain',
      }))
      break
    case 'error':
      if (reply.id === pending?.id) loadFailed(reply.message)
      else if (reply.id === runId) {
        runId = undefined
        stopping = false
        element('run-status').textContent = 'Run failed'
      } else if (reply.id === compareId) compareId = undefined
      else if (reply.id === exportId) exportId = undefined
      else if (reply.id === matrixId && !pending) element('matrix-size').textContent = 'Matrix unavailable'
      else return
      errorNotice(reply.message)
      break
  }
  syncControls()
}

function send(request: BabelRequest) {
  if (!worker) {
    worker = new Worker(new URL('./babel-worker.ts', import.meta.url), { type: 'module' })
    worker.addEventListener('message', ({ data }: MessageEvent<BabelReply>) => {
      try {
        receive(data)
      } catch (error) {
        report(error)
        syncControls()
      }
    })
    worker.addEventListener('error', () => {
      worker?.terminate()
      worker = undefined
      model = undefined
      runId = undefined
      paintModel()
      loadFailed('The browser could not load the Babel engine.')
    })
  }
  worker.postMessage(request, request.type === 'load' && request.kind === 'raw' ? [request.bytes.buffer] : [])
}

function beginLoad(route?: string) {
  if (runId !== undefined) send({ type: 'stop', id: runId })
  pending = { id: ++sequence, route }
  runId = exportId = compareId = matrixId = undefined
  stopping = false
  errorNotice()
  notice('Loading Babel mind…')
  syncControls()
  return pending.id
}

function loadFailed(message: string) {
  const route = pending?.route
  pending = undefined
  if (route) {
    model = undefined
    paintModel()
  } else if (model) {
    element('run-status').textContent = 'Ready'
    requestMatrix()
  }
  notice()
  errorNotice(message)
  syncControls()
}

function newMind(load: BabelLoad) {
  if (location.hash !== babelRoute()) location.hash = babelRoute()
  send({ type: 'load', id: beginLoad(), ...load })
}

export function openResearchModel(bytes: BabelBytes) {
  newMind({ kind: 'raw', bytes })
}

export function openBabelView(hash: string, v1Address?: string) {
  if (!defaultSourceSet && v1Address !== undefined) {
    sourceInput.value = v1Address
    defaultSourceSet = true
  }
  if (hash === babelRoute()) {
    if (pending?.route && !pending.posted) {
      pending = undefined
      notice()
      if (model) {
        element('run-status').textContent = 'Ready'
        requestMatrix()
      }
      syncControls()
    }
    return
  }
  const modelId = hash.slice('#/babel/'.length)
  if (!isBabelId(modelId)) {
    beginLoad(modelId || hash)
    loadFailed('Use a valid local Babel model ID.')
    return
  }
  if (model?.metadata.model_id === modelId && !pending) return
  const id = beginLoad(modelId)
  void readBabelAddress(modelId).then((bytes) => {
    if (pending?.id !== id) return
    if (!bytes) {
      loadFailed('This Babel address is unavailable in this browser. Import its address file to open the mind.')
      return
    }
    pending.posted = true
    send({ type: 'load', id, kind: 'raw', bytes })
  }).catch(() => {
    if (pending?.id === id) loadFailed('The saved Babel address could not be opened.')
  })
}

for (const kind of ['random', 'previous', 'next'] as const) {
  element(kind).addEventListener('click', () => newMind({ kind }))
}

function formMind(id: string, load: () => BabelLoad) {
  element<HTMLFormElement>(id).addEventListener('submit', (event) => {
    event.preventDefault()
    try {
      newMind(load())
    } catch (error) {
      report(error)
    }
  })
}
formMind('seed-form', () => ({ kind: 'seeded', value: parseAddress(seedInput.value) }))
formMind('convert-form', () => ({ kind: 'convert', value: parseAddress(sourceInput.value) }))
formMind('visit-form', () => ({ kind: 'raw', bytes: parseBabelHex(addressInput.value) }))

element('import').addEventListener('click', () => fileInput.click())
fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0]
  fileInput.value = ''
  if (!file) return
  const startingSequence = sequence
  try {
    const bytes = await readBabelAddressFile(file)
    if (startingSequence === sequence && location.hash.startsWith(babelRoute())) newMind({ kind: 'raw', bytes })
  } catch (error) {
    if (startingSequence === sequence) report(error)
  }
})

for (const [button, format] of [['export', 'babel'], ['export-hex', 'hex']] as const) {
  element(button).addEventListener('click', () => {
    if (!model || pending) return
    exportId = ++sequence
    errorNotice()
    send({ type: 'export', id: exportId, modelId: model.id, format })
    syncControls()
  })
}

element('search').addEventListener('click', () => {
  chooseBabelSearch(model?.address)
  location.hash = '#/search'
})

element<HTMLFormElement>('run-form').addEventListener('submit', (event) => {
  event.preventDefault()
  if (!model || pending || runId !== undefined) return
  output = []
  paintOutput()
  errorNotice()
  element('run-status').textContent = 'Running…'
  runId = ++sequence
  send({ type: 'run', id: runId, modelId: model.id, prompt: prompt.value, byteLimit: limit.valueAsNumber,
    validUtf8: element<HTMLInputElement>('valid-utf8').checked })
  syncControls()
})

element('stop').addEventListener('click', () => {
  if (runId === undefined) return
  stopping = true
  send({ type: 'stop', id: runId })
  syncControls()
})

element('compare').addEventListener('click', () => {
  if (!model?.metadata.conversion || pending || !limit.reportValidity()) return
  compareId = ++sequence
  errorNotice()
  element('comparison').hidden = true
  send({ type: 'compare', id: compareId, modelId: model.id, prompt: prompt.value, byteLimit: limit.valueAsNumber })
  syncControls()
})

for (const field of [matrixSelect, weightFormat]) field.addEventListener('change', requestMatrix)
for (const field of [rowInput, columnInput]) {
  field.addEventListener('change', () => chooseCell(rowInput.valueAsNumber, columnInput.valueAsNumber))
}
function locateCell(event: PointerEvent) {
  if (!currentMatrix || pending) return
  const rect = canvas.getBoundingClientRect()
  chooseCell(Math.floor((event.clientY - rect.top) / rect.height * currentMatrix.info.rows),
    Math.floor((event.clientX - rect.left) / rect.width * currentMatrix.info.columns))
}
canvas.addEventListener('pointermove', (event) => {
  if (event.pointerType === 'mouse') locateCell(event)
})
canvas.addEventListener('pointerdown', locateCell)
