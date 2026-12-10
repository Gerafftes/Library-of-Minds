import init, {
  WasmExperiment,
  WasmResearchRun,
  researchBenchmark,
  researchGenerate,
  researchReference,
  researchIntervention,
  researchFrozenMask,
  researchTensorScope,
  researchManualMutation,
  researchRestoreLineage,
  researchWeights,
} from '../wasm/mind_engine.js'
import { parseBabelHex } from '../babel-address'
import type { Profile, Progress, Request } from './research-types'

const ready = init()
const cache = new Map<string, Profile>()
let run: WasmResearchRun | undefined
let runtime = ''
let timer: ReturnType<typeof setTimeout> | undefined
let since = 0
let accumulated = 0
let paused = false
let lastUpdate = 0
const elapsed = () => Math.min(0xffffffff, Math.round(accumulated + (paused ? 0 : performance.now() - since)))
const send = (op: string, value?: unknown) => self.postMessage({ op, value })

function finish() {
  const active = run!
  run = undefined
  clearTimeout(timer)
  const archive = active.finish(runtime, elapsed())
  try {
    send('finished', archive.json())
  } finally {
    archive.free()
  }
}

function failure(e: unknown) {
  clearTimeout(timer)
  run?.free()
  run = undefined
  send('error', e instanceof Error ? e.message : String(e))
}

function advance() {
  if (!run || paused) return
  try {
    const until = performance.now() + 16
    let progress: Progress
    do {
      progress = JSON.parse(run.step(elapsed()))
    } while (!progress.stop_reason && performance.now() < until)
    if (progress.stop_reason || performance.now() - lastUpdate > 80) {
      send('progress', progress)
      lastUpdate = performance.now()
    }
    if (progress.stop_reason) finish()
    else timer = setTimeout(advance, 0)
  } catch (e) {
    failure(e)
  }
}

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  try {
    await ready
    switch (data.op) {
      case 'start':
        if (run) throw new Error('A search is already running.')
        run = new WasmResearchRun(JSON.stringify(data.config), data.starts)
        if (data.lineages?.length) run.attachLineages(JSON.stringify(data.lineages))
        runtime = data.runtime
        since = performance.now()
        accumulated = 0
        paused = false
        lastUpdate = -Infinity
        timer = setTimeout(advance, 0)
        break
      case 'resumeCheckpoint':
        if (run) throw new Error('A search is already running.')
        run = WasmResearchRun.resumeCheckpoint(data.text)
        runtime = data.runtime
        since = performance.now()
        accumulated = run.activeMilliseconds()
        paused = false
        lastUpdate = -Infinity
        timer = setTimeout(advance, 0)
        break
      case 'checkpoint':
        if (run && paused) send('checkpoint', run.checkpoint(elapsed()))
        break
      case 'reference':
        send('reference', JSON.parse(researchReference(data.bytes, data.prompt, data.maxBytes, data.suite ? JSON.stringify(data.suite) : '')))
        break
      case 'intervention':
        send('intervention', JSON.parse(researchIntervention(data.bytes, data.donor, JSON.stringify(data.config))))
        break
      case 'tensorScope':
        send('tensorScope', JSON.parse(researchTensorScope(data.scope)))
        break
      case 'frozenMask':
        send('frozenMask', JSON.parse(researchFrozenMask(JSON.stringify(data.scope))))
        break
      case 'pause':
        if (run && !paused) {
          accumulated += performance.now() - since
          paused = true
          clearTimeout(timer)
          send('paused')
        }
        break
      case 'resume':
        if (run && paused) {
          since = performance.now()
          paused = false
          send('resumed')
          timer = setTimeout(advance, 0)
        }
        break
      case 'stop':
        if (run) {
          run.stop()
          finish()
        }
        break
      case 'generate':
        send('model', researchGenerate(JSON.stringify(data.distribution), data.seed))
        break
      case 'weights':
        send('weights', JSON.parse(researchWeights(data.bytes)))
        break
      case 'mutate': {
        const { hex, lineage } = JSON.parse(
          researchManualMutation(
            data.bytes,
            JSON.stringify(data.mutation),
            data.seed,
            data.lineage ? JSON.stringify(data.lineage) : ''
          )
        )
        send('mutation', { bytes: parseBabelHex(hex), lineage })
        break
      }
      case 'readLineage': {
        const bytes = researchRestoreLineage(data.text)
        send('lineage', { bytes, lineage: JSON.parse(data.text) })
        break
      }
      case 'benchmark': {
        const profiles = data.families.map((family) => {
          const key = JSON.stringify([data.id, family, data.split, data.seed, data.rounds])
          let p = cache.get(key)
          if (!p) {
            p = JSON.parse(
              researchBenchmark(
                data.bytes,
                JSON.stringify(family),
                JSON.stringify(data.split),
                data.seed,
                data.rounds
              )
            ) as Profile
            if (cache.size >= 24) cache.delete(cache.keys().next().value!)
            cache.set(key, p)
          }
          return p
        })
        send('profile', profiles)
        break
      }
      case 'cohort':
      case 'import':
      case 'restore':
      case 'assess':
      case 'assessFrozen':
      case 'assessGuided': {
        const archive = WasmExperiment.fromJSON(data.text)
        try {
          if (data.op === 'cohort') {
            while (!archive.cohortStep(8)) await new Promise((resolve) => setTimeout(resolve, 0))
            send('associations', JSON.parse(archive.cohort()))
          } else if (data.op === 'restore')
            send('lineage', {
              bytes: archive.restore(data.index),
              lineage: JSON.parse(archive.lineage(data.index)),
            })
          else if (data.op === 'import') send('imported', archive.json())
          else if (data.op === 'assessGuided') {
            archive.assessGuided(data.seed, 64, data.comparisons, data.exploratory)
            send('assessed', archive.json())
          } else if (data.op === 'assessFrozen') {
            archive.assessFrozenCore(data.seed, data.rounds, data.comparisons, data.exploratory)
            send('assessed', archive.json())
          } else {
            archive.assessDesign(data.rounds, data.finalists, data.exploratory, data.seed)
            send('assessed', archive.json())
          }
        } finally {
          archive.free()
        }
        break
      }
    }
  } catch (e) {
    failure(e)
  }
}
