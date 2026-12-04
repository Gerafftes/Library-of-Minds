import { parseAddress } from './address'
import { babelAddressVersion, babelDigest, decodeBabelAddress, encodeBabelAddress, hexBytes, isBabelId, maxBabelResults, sequentialBabelLimit } from './babel-address'
import type { BabelBytes } from './babel-address'
import { initialProgress, isActive } from './search-protocol'
import type { BabelAddressMap, SearchConfig, SearchProgress, SearchResult, StopReason } from './search-protocol'

export interface SavedSearch {
  schema_version: 1 | 2
  address_version: 'v1' | typeof babelAddressVersion
  strategy_version: 'splitmix64-permutation-v1' | 'sequential-u64-v1' | 'babel-splitmix64-v1' | 'babel-sequential-le-v1'
  inference: { decoding: 'greedy'; valid_utf8: false; context_bytes: 128; target_bytes: number }
  id: string
  source: 'local' | 'imported'
  started_at: string
  updated_at: string
  config: SearchConfig
  progress: SearchProgress
  active_time_ms: number
  stop_reason: StopReason
}

export type SearchArchive = SavedSearch & { results: SearchResult[] }

export const maxTargetBytes = 1024
const encoder = new TextEncoder()

export function targetSize(value: string) {
  return encoder.encode(value).length
}

function strategyVersion({ strategy, space }: SearchConfig) {
  if (space === 'q8') return strategy === 'random' ? 'babel-splitmix64-v1' : 'babel-sequential-le-v1'
  return strategy === 'random' ? 'splitmix64-permutation-v1' : 'sequential-u64-v1'
}

export function newSearch(config: SearchConfig): SearchArchive {
  const timestamp = new Date().toISOString()
  return {
    schema_version: config.space === 'q8' ? 2 : 1,
    address_version: config.space === 'q8' ? babelAddressVersion : 'v1',
    strategy_version: strategyVersion(config),
    inference: { decoding: 'greedy', valid_utf8: false, context_bytes: 128, target_bytes: targetSize(config.target) },
    id: crypto.randomUUID(),
    source: 'local',
    started_at: timestamp,
    updated_at: timestamp,
    config,
    progress: initialProgress(config),
    active_time_ms: 0,
    stop_reason: null,
    results: [],
  }
}

export function asSaved<T extends SavedSearch>(run: T): T {
  if (!isActive(run.progress)) return run
  return { ...run, progress: { ...run.progress, status: 'stopped' }, stop_reason: 'interrupted' }
}

function invalid(): never {
  throw new Error('Choose a valid Library of Minds search results file.')
}

function object(value: unknown): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) invalid()
  return value as Record<string, unknown>
}

function label(value: unknown): string {
  if (typeof value !== 'string') invalid()
  return value
}

function integer(value: unknown, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) invalid()
  return value
}

function number(value: unknown, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) invalid()
  return value
}

function address(value: unknown) {
  try {
    return parseAddress(label(value))
  } catch {
    return invalid()
  }
}

function date(value: unknown) {
  const timestamp = Date.parse(label(value))
  if (!Number.isFinite(timestamp)) invalid()
  return new Date(timestamp).toISOString()
}

function modelId(value: unknown): string {
  if (!isBabelId(value)) invalid()
  return value
}

function decodeConfig(value: unknown, q8: boolean): SearchConfig {
  const config = object(value)
  const { strategy, mode } = config
  if (strategy !== 'random' && strategy !== 'sequential') invalid()
  if (mode !== 'exact' && mode !== 'probability') invalid()
  const target = label(config.target)
  const bytes = targetSize(target)
  if (bytes < 1 || bytes > maxTargetBytes) invalid()
  return {
    prompt: label(config.prompt), target, strategy, mode,
    ...(q8 ? { space: 'q8' } : {}),
    address: q8 && strategy === 'sequential' ? modelId(config.address) : address(config.address),
    budget: integer(config.budget, 1, 0xffff_ffff),
    max_results: integer(config.max_results, 1, q8 ? maxBabelResults : 1000),
    time_limit_ms: config.time_limit_ms === null ? null : integer(config.time_limit_ms, 1, Number.MAX_SAFE_INTEGER),
  }
}

function decodeProgress(value: unknown, config: SearchConfig): SearchProgress {
  const progress = object(value)
  const { status } = progress
  if (status !== 'running' && status !== 'paused' && status !== 'completed' && status !== 'exhausted' && status !== 'stopped') invalid()
  const checked = integer(progress.checked, 0, config.budget)
  const remaining = integer(progress.remaining, config.budget - checked, config.budget - checked)
  const best_score = progress.best_score === null ? null : number(progress.best_score, -Infinity, 0)
  if (status === 'completed' && remaining !== 0 || config.mode === 'exact' && best_score !== null) invalid()
  return { status, checked, remaining, best_score, exact_matches: integer(progress.exact_matches, 0, checked) }
}

function decodeResults(value: unknown, config: SearchConfig, checked: number): SearchResult[] {
  if (!Array.isArray(value) || value.length > Math.min(config.max_results, checked)) invalid()
  const targetBytes = encoder.encode(config.target)
  const scored = config.mode === 'probability'
  const addresses = new Set<string>()
  const positions = new Set<number>()
  return value.map((entry) => {
    const result = object(entry)
    const weight_hash = label(result.weight_hash)
    const position = integer(result.position, 1, checked)
    const q8 = config.space === 'q8'
    const mindAddress = q8 ? modelId(result.address) : address(result.address)
    if (!isBabelId(weight_hash) || positions.has(position) || addresses.has(mindAddress) || q8 && result.model_id !== mindAddress) invalid()
    positions.add(position)
    addresses.add(mindAddress)
    if (!Array.isArray(result.generated_bytes) || result.generated_bytes.length !== targetBytes.length) invalid()
    const generated_bytes = result.generated_bytes.map((byte) => integer(byte, 0, 255))
    const { exact_match } = result
    if (exact_match !== generated_bytes.every((byte, index) => byte === targetBytes[index])) invalid()
    if (!scored && (!exact_match || result.total_log_probability !== null || result.mean_log_probability !== null)) invalid()
    const total = scored ? number(result.total_log_probability, -Infinity, 0) : null
    const mean = scored ? number(result.mean_log_probability, -Infinity, 0) : null
    if (total !== null && mean !== null) {
      const precision = 4 * Number.EPSILON * Math.max(1, Math.abs(mean))
      if (Math.abs(total / targetBytes.length - mean) > precision) invalid()
    }
    return {
      address: mindAddress, weight_hash, position, exact_match, generated_bytes,
      ...(q8 ? { model_id: mindAddress } : {}),
      total_log_probability: total,
      mean_log_probability: mean,
      duration_ms: number(result.duration_ms, 0, Infinity),
    }
  })
}

function referencedAddresses(run: SearchArchive) {
  if (run.config.space !== 'q8') return new Set<string>()
  const ids = new Set(run.results.map((result) => result.address))
  if (run.config.strategy === 'sequential') ids.add(run.config.address)
  return ids
}

export async function importSearch(value: unknown): Promise<{ run: SearchArchive; addresses: BabelAddressMap }> {
  const data = object(value)
  const inference = object(data.inference)
  const q8 = data.schema_version === 2 && data.address_version === babelAddressVersion
  const v1 = (data.schema_version === 1 || data.schema_version === 2) && data.address_version === 'v1'
  if ((!q8 && !v1) || inference.decoding !== 'greedy' || inference.valid_utf8 !== false) invalid()
  const config = decodeConfig(data.config, q8)
  if (inference.context_bytes !== undefined && inference.context_bytes !== 128) invalid()
  if (inference.target_bytes !== undefined && inference.target_bytes !== targetSize(config.target)) invalid()
  if (data.strategy_version !== strategyVersion(config)) invalid()
  const progress = decodeProgress(data.progress, config)
  const stopReason = data.stop_reason
  if (stopReason !== null && stopReason !== 'time-limit' && stopReason !== 'interrupted' && stopReason !== 'error') invalid()
  const run = asSaved({
    ...newSearch(config),
    source: 'imported',
    started_at: date(data.started_at),
    progress,
    active_time_ms: integer(data.active_time_ms, 0, Number.MAX_SAFE_INTEGER),
    stop_reason: stopReason,
    results: decodeResults(data.results, config, progress.checked),
  } satisfies SearchArchive)
  const addresses: BabelAddressMap = new Map()
  if (q8) {
    const expected = referencedAddresses(run)
    const encoded = Object.entries(object(data.addresses))
    if (encoded.length !== expected.size) invalid()
    for (const [id, value] of encoded) {
      if (!expected.has(id)) invalid()
      const bytes = decodeBabelAddress(label(value))
      if (hexBytes(await babelDigest(bytes)) !== id) invalid()
      addresses.set(id, bytes)
    }
    if (config.strategy === 'sequential') {
      const start = addresses.get(config.address)
      if (!start) invalid()
      config.sequential_limit = sequentialBabelLimit(start)
      if (progress.checked > config.sequential_limit) invalid()
    }
  }
  return { run, addresses }
}

let database: Promise<IDBDatabase> | undefined

interface StoredBabelAddress {
  runId: string
  modelId: string
  bytes: BabelBytes
}

function openDatabase() {
  return database ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('library-of-minds-search', 2)
    request.onupgradeneeded = (event) => {
      if (event.oldVersion < 1) {
        request.result.createObjectStore('runs', { keyPath: 'id' })
        request.result.createObjectStore('results')
      }
      const addresses = request.result.createObjectStore('babel-addresses', { keyPath: ['runId', 'modelId'] })
      addresses.createIndex('model-id', 'modelId')
    }
    request.onsuccess = () => {
      request.result.onversionchange = () => {
        request.result.close()
        database = undefined
      }
      resolve(request.result)
    }
    request.onerror = () => reject(request.error)
    request.onblocked = () => reject(new Error('Search storage is blocked.'))
  })
}

function read<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

export async function listSearches(): Promise<SavedSearch[]> {
  const db = await openDatabase()
  return read(db.transaction('runs').objectStore('runs').getAll())
}

export async function readSearch(id: string): Promise<SearchArchive | undefined> {
  const db = await openDatabase()
  const transaction = db.transaction(['runs', 'results'])
  const [run, results] = await Promise.all([
    read<SavedSearch | undefined>(transaction.objectStore('runs').get(id)),
    read<SearchResult[] | undefined>(transaction.objectStore('results').get(id)),
  ])
  return run && results ? asSaved({ ...run, results }) : undefined
}

export async function readBabelAddress(id: string): Promise<BabelBytes | undefined> {
  const db = await openDatabase()
  const index = db.transaction('babel-addresses').objectStore('babel-addresses').index('model-id')
  const entry = await read<StoredBabelAddress | undefined>(index.get(id))
  return entry?.bytes
}

export async function exportSearch(run: SearchArchive, pending: BabelAddressMap | undefined) {
  if (run.config.space !== 'q8') return JSON.stringify(run)
  const ids = [...referencedAddresses(run)]
  const db = ids.some((id) => !pending?.has(id)) ? await openDatabase() : undefined
  const store = db?.transaction('babel-addresses').objectStore('babel-addresses')
  const addresses: Record<string, string> = {}
  await Promise.all(ids.map(async (id) => {
    let bytes = pending?.get(id)
    if (!bytes && store) {
      const entry = await read<StoredBabelAddress | undefined>(store.get([run.id, id]))
      bytes = entry?.bytes
    }
    if (!bytes) throw new Error('A retained Babel address is unavailable.')
    addresses[id] = encodeBabelAddress(bytes)
  }))
  return JSON.stringify({ ...run, addresses })
}

export async function saveSearch(archive: SearchArchive, addresses: BabelAddressMap) {
  const db = await openDatabase()
  const { results, ...run } = archive
  const q8 = run.config.space === 'q8'
  const stores = q8 ? ['runs', 'results', 'babel-addresses'] : ['runs', 'results']
  const transaction = db.transaction(stores, 'readwrite')
  const done = new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve()
    transaction.onabort = () => reject(transaction.error)
  })
  transaction.objectStore('runs').put(run)
  transaction.objectStore('results').put(results, run.id)
  if (q8) {
    const addressStore = transaction.objectStore('babel-addresses')
    const retained = referencedAddresses(archive)
    const existing = addressStore.getAllKeys(IDBKeyRange.bound([run.id, ''], [run.id, '\uffff']))
    existing.onsuccess = () => {
      for (const key of existing.result as [string, string][]) {
        if (!retained.has(key[1])) addressStore.delete(key)
      }
      for (const [modelId, bytes] of addresses) {
        if (retained.has(modelId)) addressStore.put({ runId: run.id, modelId, bytes } satisfies StoredBabelAddress)
      }
    }
  }
  return done
}
