export interface SearchConfig {
  prompt: string
  target: string
  strategy: 'random' | 'sequential'
  address: string
  mode: 'exact' | 'probability'
  budget: number
  max_results: number
  time_limit_ms: number | null
}

export interface SearchProgress {
  status: 'running' | 'paused' | 'completed' | 'exhausted' | 'stopped'
  checked: number
  remaining: number
  exact_matches: number
  best_score: number | null
}

export interface SearchResult {
  address: string
  weight_hash: string
  position: number
  generated_bytes: number[]
  exact_match: boolean
  total_log_probability: number | null
  mean_log_probability: number | null
  duration_ms: number
}

export type StopReason = 'time-limit' | 'interrupted' | 'error' | null

export type SearchRequest =
  | { type: 'start'; id: string; config: SearchConfig }
  | { type: 'pause' | 'resume' | 'stop'; id: string }

export interface SearchSnapshot {
  id: string
  progress: SearchProgress
  active_time_ms: number
  results?: SearchResult[]
  wasm_bytes?: number
  stop_reason: StopReason
  error?: string
}

export function initialProgress(config: SearchConfig): SearchProgress {
  return { status: 'running', checked: 0, remaining: config.budget, exact_matches: 0, best_score: null }
}

export function isActive(progress: SearchProgress) {
  return progress.status === 'running' || progress.status === 'paused'
}
