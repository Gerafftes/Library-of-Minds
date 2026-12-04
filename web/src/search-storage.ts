import { parseAddress } from './address'
import { initialProgress, isActive } from './search-protocol'
import type { SearchConfig, SearchProgress, SearchResult, StopReason } from './search-protocol'

export interface SavedSearch {
  schema_version: 1
  address_version: 'v1'
  strategy_version: 'splitmix64-permutation-v1' | 'sequential-u64-v1'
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

function strategyVersion(strategy: SearchConfig['strategy']) {
  return strategy === 'random' ? 'splitmix64-permutation-v1' : 'sequential-u64-v1'
}

export function newSearch(config: SearchConfig): SearchArchive {
  const timestamp = new Date().toISOString()
  return {
    schema_version: 1,
    address_version: 'v1',
    strategy_version: strategyVersion(config.strategy),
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
  throw new Error('Choose a valid V1 Library of Minds search results file.')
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

function decodeConfig(value: unknown): SearchConfig {
  const config = object(value)
  const { strategy, mode } = config
  if (strategy !== 'random' && strategy !== 'sequential') invalid()
  if (mode !== 'exact' && mode !== 'probability') invalid()
  const target = label(config.target)
  const bytes = targetSize(target)
  if (bytes < 1 || bytes > maxTargetBytes) invalid()
  return {
    prompt: label(config.prompt), target, strategy, mode,
    address: address(config.address),
    budget: integer(config.budget, 1, 0xffff_ffff),
    max_results: integer(config.max_results, 1, 1000),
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
    const mindAddress = address(result.address)
    if (!/^[0-9a-f]{64}$/.test(weight_hash) || positions.has(position) || addresses.has(mindAddress)) invalid()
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
      total_log_probability: total,
      mean_log_probability: mean,
      duration_ms: number(result.duration_ms, 0, Infinity),
    }
  })
}

export function importSearch(value: unknown): SearchArchive {
  const data = object(value)
  const inference = object(data.inference)
  if (data.schema_version !== 1 || data.address_version !== 'v1' || inference.decoding !== 'greedy' || inference.valid_utf8 !== false) invalid()
  const config = decodeConfig(data.config)
  if (inference.context_bytes !== undefined && inference.context_bytes !== 128) invalid()
  if (inference.target_bytes !== undefined && inference.target_bytes !== targetSize(config.target)) invalid()
  if (data.strategy_version !== strategyVersion(config.strategy)) invalid()
  const progress = decodeProgress(data.progress, config)
  const stopReason = data.stop_reason
  if (stopReason !== null && stopReason !== 'time-limit' && stopReason !== 'interrupted' && stopReason !== 'error') invalid()
  return asSaved({
    ...newSearch(config),
    source: 'imported',
    started_at: date(data.started_at),
    progress,
    active_time_ms: integer(data.active_time_ms, 0, Number.MAX_SAFE_INTEGER),
    stop_reason: stopReason,
    results: decodeResults(data.results, config, progress.checked),
  } satisfies SearchArchive)
}

let database: Promise<IDBDatabase> | undefined

function openDatabase() {
  return database ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('library-of-minds-search', 1)
    request.onupgradeneeded = () => {
      request.result.createObjectStore('runs', { keyPath: 'id' })
      request.result.createObjectStore('results')
    }
    request.onsuccess = () => resolve(request.result)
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

export async function saveSearch({ results, ...run }: SearchArchive) {
  const db = await openDatabase()
  const transaction = db.transaction(['runs', 'results'], 'readwrite')
  const done = new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve()
    transaction.onabort = () => reject(transaction.error)
  })
  transaction.objectStore('runs').put(run)
  transaction.objectStore('results').put(results, run.id)
  return done
}
