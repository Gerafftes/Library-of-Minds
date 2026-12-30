import init, { WasmMind } from './wasm/mind_engine.js'
import type { ByteLogits, Reply, Request, Statistics } from './protocol'

const scope = self as unknown as DedicatedWorkerGlobalScope
let engine: ReturnType<typeof init> | undefined
let model: { id: number; mind: WasmMind } | undefined
let generation: { id: number; started: number } | undefined

function send(reply: Reply, transfer: Transferable[] = []) {
  scope.postMessage(reply, transfer)
}

function fail(request: Request, error: unknown) {
  send({
    type: 'error',
    id: request.id,
    operation: request.type,
    message: error instanceof Error ? error.message : String(error),
  })
}

function finish(stopped: boolean) {
  if (!generation) return
  const { id, started } = generation
  generation = undefined
  send({ type: 'finished', id, elapsed: performance.now() - started, stopped })
}

function run(request: Extract<Request, { type: 'run' }>, mind: WasmMind) {
  finish(true)
  generation = { id: request.id, started: performance.now() }
  const active = generation
  try {
    mind.start(request.prompt, request.byteLimit, request.validUtf8)
  } catch (error) {
    generation = undefined
    fail(request, error)
    return
  }

  function slice() {
    if (generation !== active) return
    const deadline = performance.now() + 8
    const bytes: number[] = []
    const logits: ByteLogits[] = []
    let finished = false
    try {
      do {
        const scores = new Float32Array(256)
        const byte = mind.stepWithLogits(scores)
        if (byte < 0) {
          finished = true
          break
        }
        bytes.push(byte)
        logits.push(scores)
      } while (bytes.length < 16 && performance.now() < deadline)
    } catch (error) {
      publishBytes(bytes, logits)
      generation = undefined
      fail(request, error)
      return
    }
    publishBytes(bytes, logits)
    if (finished) {
      finish(false)
    } else {
      setTimeout(slice, 0)
    }
  }

  function publishBytes(bytes: number[], logits: ByteLogits[]) {
    if (bytes.length === 0) return
    const chunk = Uint8Array.from(bytes)
    send({ type: 'progress', id: active.id, bytes: chunk, logits, elapsed: performance.now() - active.started },
      [chunk.buffer, ...logits.map(row => row.buffer)])
  }

  slice()
}

function install(request: Extract<Request, { type: 'load' | 'import' }>) {
  finish(true)
  const candidate = request.type === 'load'
    ? new WasmMind(request.address)
    : WasmMind.importModel(request.bytes)
  let stats: Statistics
  try {
    stats = JSON.parse(candidate.statistics()) as Statistics
  } catch (error) {
    candidate.free()
    throw error
  }
  model?.mind.free()
  model = { id: request.id, mind: candidate }
  send({ type: 'model', id: request.id, stats })
}

function apply(request: Request) {
  if (request.type === 'load' || request.type === 'import') {
    install(request)
    return
  }
  if (request.type === 'stop') {
    if (generation?.id === request.id) finish(true)
    return
  }
  if (!model || request.modelId !== model.id) return
  const { mind } = model
  switch (request.type) {
    case 'run':
      run(request, mind)
      break
    case 'weights': {
      const values = mind.weights(request.name) as Float32Array<ArrayBuffer>
      send({ type: 'weights', id: request.id, name: request.name, values }, [values.buffer])
      break
    }
    case 'export': {
      const bytes = mind.exportModel() as Uint8Array<ArrayBuffer>
      send({ type: 'export', id: request.id, bytes }, [bytes.buffer])
      break
    }
  }
}

scope.addEventListener('message', async ({ data }: MessageEvent<Request>) => {
  try {
    await (engine ??= init())
    apply(data)
  } catch (error) {
    fail(data, error)
  }
})
