import init, { WasmBehaviorRun } from '../wasm/mind_engine.js'
import type { AtlasMessage, AtlasPhase, AtlasRequest, AtlasView } from './atlas-types'

const ready = init()
let run: WasmBehaviorRun | undefined
let timer: ReturnType<typeof setTimeout> | undefined
let lastUpdate = 0

const send = (message: AtlasMessage) => self.postMessage(message)
const view = (): AtlasView => JSON.parse(run!.view())
const state = (phase: AtlasPhase) => ({ phase, view: view() })

function halt() {
  clearTimeout(timer)
  timer = undefined
}
function replace(next: WasmBehaviorRun) {
  halt()
  run?.free()
  run = next
}
function tick() {
  const started = performance.now()
  try {
    do {
      if (!run!.step()) {
        halt()
        send({ update: state('complete') })
        return
      }
    } while (performance.now() - started < 24)
    if (performance.now() - lastUpdate > 120) {
      lastUpdate = performance.now()
      send({ update: state('running') })
    }
    timer = setTimeout(tick, 0)
  } catch (error) {
    halt()
    send({ id: -1, error: String(error) })
  }
}

self.onmessage = async ({ data }: MessageEvent<AtlasRequest & { id: number }>) => {
  const { id } = data
  try {
    await ready
    let value: unknown
    switch (data.op) {
      case 'search': {
        const { suite, config, budget, limits } = data.options
        replace(new WasmBehaviorRun(JSON.stringify(suite), JSON.stringify(config), budget, JSON.stringify(limits)))
        value = state('paused')
        break
      }
      case 'mapping':
        replace(WasmBehaviorRun.mapping(JSON.stringify(data.suite), JSON.stringify(data.group), data.title, data.budget, JSON.stringify(data.limits)))
        value = state('mapped')
        break
      case 'restore': {
        replace(WasmBehaviorRun.restore(data.text))
        const restored = view()
        value = { phase: restored.config ? (restored.has_budget ? 'paused' : 'complete') : 'mapped', view: restored }
        break
      }
      case 'add':
        run!.add_model(data.bytes, data.name)
        value = state('mapped')
        break
      case 'pause':
      case 'stop':
        halt()
        value = state(data.op === 'pause' ? 'paused' : 'stopped')
        break
      case 'resume':
        if (timer === undefined) timer = setTimeout(tick, 0)
        value = state('running')
        break
      case 'archive':
        value = run!.checkpoint()
        break
      case 'inspect':
        value = JSON.parse(run!.inspect(data.modelId))
        break
      case 'address':
        value = run!.address(data.modelId)
        break
    }
    send({ id, value })
  } catch (error) {
    send({ id, error: String(error) })
  }
}
