import init, { WasmBabelSearch, WasmSearch } from './wasm/mind_engine.js'
import type { BabelBytes } from './babel-address'
import { initialProgress, isActive } from './search-protocol'
import type { SearchProgress, SearchRequest, SearchResult, SearchSnapshot, StopReason } from './search-protocol'

const scope = self as unknown as DedicatedWorkerGlobalScope
let engine: ReturnType<typeof init> | undefined
let active: Run | undefined

interface Run {
  id: string
  progress: SearchProgress
  timeLimit: number | null
  elapsed: number
  activeSince?: number
  timer?: ReturnType<typeof setTimeout>
  mind?: WasmBabelSearch | WasmSearch
  retained: Set<number>
  memory?: WebAssembly.Memory
  lastReport: number
  lastResultsAt: number
  lastResultsChecked: number
}

function elapsed(run: Run, now = performance.now()) {
  return run.elapsed + (run.activeSince === undefined ? 0 : now - run.activeSince)
}

function hold(run: Run) {
  clearTimeout(run.timer)
  run.elapsed = elapsed(run)
  run.activeSince = undefined
}

function readProgress(run: Run) {
  if (run.mind) run.progress = JSON.parse(run.mind.progress()) as SearchProgress
}

function publish(run: Run, forceResults = false, reason: StopReason = null) {
  const now = performance.now()
  const snapshot: SearchSnapshot = {
    id: run.id,
    progress: run.progress,
    active_time_ms: Math.round(elapsed(run, now)),
    wasm_bytes: run.memory?.buffer.byteLength,
    stop_reason: reason,
  }
  const transfer: Transferable[] = []
  if (forceResults || (now - run.lastResultsAt >= 1000 && run.progress.checked !== run.lastResultsChecked)) {
    snapshot.results = run.mind ? JSON.parse(run.mind.results()) as SearchResult[] : []
    if (run.mind instanceof WasmBabelSearch) {
      snapshot.addresses = new Map()
      for (const result of snapshot.results) {
        if (run.retained.has(result.position)) continue
        const bytes = run.mind.resultAddress(result.position) as BabelBytes
        snapshot.addresses.set(result.address, bytes)
        transfer.push(bytes.buffer)
      }
      run.retained = new Set(snapshot.results.map((result) => result.position))
    }
    run.lastResultsAt = now
    run.lastResultsChecked = run.progress.checked
  }
  run.lastReport = now
  scope.postMessage(snapshot, transfer)
}

function release(run: Run) {
  active = undefined
  run.mind?.free()
}

function finish(run: Run, reason: StopReason = null) {
  hold(run)
  publish(run, true, reason)
  release(run)
}

function fail(run: Run, error: unknown) {
  hold(run)
  const snapshot: SearchSnapshot = {
    id: run.id,
    progress: { ...run.progress, status: 'stopped' },
    active_time_ms: Math.round(run.elapsed),
    wasm_bytes: run.memory?.buffer.byteLength,
    stop_reason: 'error',
    error: error instanceof Error ? error.message : String(error),
  }
  scope.postMessage(snapshot)
  release(run)
}

function cancel(run: Run, reason: StopReason = null) {
  run.mind?.cancel()
  run.progress = { ...run.progress, status: 'stopped' }
  readProgress(run)
  finish(run, reason)
}

function reachedLimit(run: Run, now: number) {
  return run.timeLimit !== null && elapsed(run, now) >= run.timeLimit
}

function schedule(run: Run) {
  run.timer = setTimeout(() => slice(run), 0)
}

function slice(run: Run) {
  if (active !== run || run.progress.status !== 'running' || !run.mind) return
  try {
    let now = performance.now()
    const deadline = now + 12
    for (let units = 0; units < 128 && now < deadline && !reachedLimit(run, now); units++) {
      run.mind.step(1)
      now = performance.now()
    }
    readProgress(run)
    if (!isActive(run.progress)) finish(run)
    else if (reachedLimit(run, now)) cancel(run, 'time-limit')
    else {
      if (now - run.lastReport >= 125) publish(run)
      schedule(run)
    }
  } catch (error) {
    fail(run, error)
  }
}

async function start(request: Extract<SearchRequest, { type: 'start' }>) {
  if (active) return
  const { time_limit_ms, space, sequential_limit: _sequentialLimit, ...config } = request.config
  const run: Run = {
    id: request.id,
    progress: initialProgress(request.config),
    timeLimit: time_limit_ms,
    elapsed: 0,
    lastReport: 0,
    lastResultsAt: -Infinity,
    lastResultsChecked: 0,
    retained: new Set(),
  }
  active = run
  try {
    const { memory } = await (engine ??= init())
    if (active !== run) return
    run.memory = memory
    const configJson = JSON.stringify(config)
    run.mind = space === 'q8'
      ? new WasmBabelSearch(configJson, request.sequentialAddress ?? new Uint8Array())
      : new WasmSearch(configJson)
    if (run.progress.status === 'paused') run.mind.pause()
    else run.activeSince = performance.now()
    publish(run)
    if (run.progress.status === 'running') schedule(run)
  } catch (error) {
    if (!run.memory) engine = undefined
    if (active === run) fail(run, error)
  }
}

scope.addEventListener('message', ({ data }: MessageEvent<SearchRequest>) => {
  if (data.type === 'start') {
    void start(data)
    return
  }
  const run = active
  if (!run || run.id !== data.id) return
  try {
    if (data.type === 'pause' && run.progress.status === 'running') {
      hold(run)
      run.mind?.pause()
      run.progress = { ...run.progress, status: 'paused' }
      readProgress(run)
      publish(run, true)
    } else if (data.type === 'resume' && run.progress.status === 'paused') {
      run.mind?.resume()
      run.progress = { ...run.progress, status: 'running' }
      readProgress(run)
      if (run.mind) {
        run.activeSince = performance.now()
        schedule(run)
      }
      publish(run)
    } else if (data.type === 'stop') {
      cancel(run)
    }
  } catch (error) {
    fail(run, error)
  }
})
