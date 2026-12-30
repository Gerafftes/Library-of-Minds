import init, { WasmBabelMind } from './wasm/mind_engine.js'
import type { BabelBytes } from './babel-address'
import type { BabelComparison, BabelMetadata, BabelReply, BabelRequest } from './babel-protocol'
import type { ByteLogits } from './protocol'

const scope = self as unknown as DedicatedWorkerGlobalScope
let engine: ReturnType<typeof init> | undefined
let model: { id: number; mind: WasmBabelMind } | undefined
let running: number | undefined

function send(message: BabelReply, transfer: Transferable[] = []) {
  scope.postMessage(message, transfer)
}

function fail(id: number, error: unknown) {
  send({ type: 'error', id, message: error instanceof Error ? error.message : String(error) })
}

function finish(stopped: boolean) {
  if (running === undefined) return
  send({ type: 'finished', id: running, stopped })
  running = undefined
}

function load(request: Extract<BabelRequest, { type: 'load' }>) {
  finish(true)
  let mind: WasmBabelMind
  switch (request.kind) {
    case 'random': mind = WasmBabelMind.random(); break
    case 'seeded': mind = WasmBabelMind.seeded(request.value); break
    case 'convert': mind = WasmBabelMind.convertV1(request.value); break
    case 'raw': mind = WasmBabelMind.fromAddress(request.bytes); break
    default:
      if (!model) throw new Error('Load a Babel mind first.')
      mind = model.mind
      if (request.kind === 'next') mind.next()
      else mind.previous()
  }
  const metadata = JSON.parse(mind.metadata()) as BabelMetadata
  const histogram = mind.histogram() as Uint32Array<ArrayBuffer>
  const address = mind.address() as BabelBytes
  if (model && model.mind !== mind) model.mind.free()
  model = { id: request.id, mind }
  send({ type: 'model', id: request.id, metadata, histogram, address }, [histogram.buffer, address.buffer])
}

function run(request: Extract<BabelRequest, { type: 'run' }>, mind: WasmBabelMind) {
  finish(true)
  mind.start(request.prompt, request.byteLimit, request.validUtf8)
  running = request.id
  function slice() {
    if (running !== request.id) return
    const deadline = performance.now() + 8
    const bytes: number[] = []
    const logits: ByteLogits[] = []
    let complete = false
    try {
      do {
        const scores = new Float32Array(256)
        const byte = mind.stepWithLogits(scores)
        if (byte < 0) {
          complete = true
          break
        }
        bytes.push(byte)
        logits.push(scores)
      } while (bytes.length < 16 && performance.now() < deadline)
    } catch (error) {
      running = undefined
      fail(request.id, error)
      return
    }
    if (bytes.length) {
      const chunk = Uint8Array.from(bytes)
      send({ type: 'progress', id: request.id, bytes: chunk, logits },
        [chunk.buffer, ...logits.map(row => row.buffer)])
    }
    if (complete) finish(false)
    else setTimeout(slice, 0)
  }
  slice()
}

scope.addEventListener('message', async ({ data: request }: MessageEvent<BabelRequest>) => {
  try {
    await (engine ??= init())
    if (request.type === 'load') {
      load(request)
      return
    }
    if (request.type === 'stop') {
      if (running === request.id) finish(true)
      return
    }
    if (model?.id !== request.modelId) return
    const { mind } = model
    switch (request.type) {
      case 'run': run(request, mind); break
      case 'weights': {
        const values = mind.weights(request.name, request.q8) as Float32Array<ArrayBuffer>
        send({ type: 'weights', id: request.id, name: request.name, values }, [values.buffer])
        break
      }
      case 'export': {
        const bytes = request.format === 'babel' ? mind.exportFile() as BabelBytes : new TextEncoder().encode(mind.exportHex())
        send({ type: 'export', id: request.id, format: request.format, bytes }, [bytes.buffer])
        break
      }
      case 'compare': {
        const comparison = JSON.parse(mind.compareV1(request.prompt, request.byteLimit)) as BabelComparison
        send({ type: 'compare', id: request.id, comparison })
        break
      }
    }
  } catch (error) {
    fail(request.id, error)
  }
})
