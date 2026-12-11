import type { BabelBytes } from '../babel-address'
import type { Distribution, FrozenBenchmark, FrozenScope, FrozenMask } from './research-types'

export const atlasMethods = {
  map_elites: 'MAP-Elites', random_search: 'Random Search', standard_evolution: 'Standard Evolution',
} as const
export const atlasBenchmarks = { character: 'Character Selection', retrieval: 'Two-Key Associative Retrieval' } as const
export const atlasGroups = {
  uniform_random: 'Uniform Random Q8', seeded_random: 'Seeded Random Q8',
  architecture_aware: 'Architecture-aware Random', sparse_random: 'Sparse Random',
  evolved: 'Phase 7.2 Full Model', frozen_core: 'Phase 7.2 Frozen Core', output_only: 'Phase 7.2 Output-only',
  trained_reference: 'Trained Phase 7.1 references',
  ...atlasMethods,
} as const
export type AtlasMethod = keyof typeof atlasMethods
export type AtlasGroup = keyof typeof atlasGroups
export type AtlasPhase = 'running' | 'paused' | 'stopped' | 'complete' | 'mapped'
export type AtlasSuite = {
  benchmark: FrozenBenchmark; seed: number; rounds: number; split: 'discovery'; condition: 'base'
}
export type AtlasLimits = { memory_mib: number; archive_mib: number; lineage_events: number }
export type AtlasConfig = {
  method: AtlasMethod; scope: FrozenScope; initialization_seed: string; search_seed: number
  distribution: Distribution; initial_population: number; mutation_count: number; mutation_strength: number
}
export type SearchOptions = { suite: AtlasSuite; budget: number; limits: AtlasLimits; config: AtlasConfig }
export type AtlasCell = {
  count: number; first_logit: number; improvements: number; tie_replacements: number; elite_id: string
  quality: { primary: number; mean_target_log_probability: number }
}
export type AtlasView = {
  group: AtlasGroup; title: string; suite: AtlasSuite; config: AtlasConfig | null; root_id: string | null
  mask: FrozenMask | null; cells: Partial<Record<number, AtlasCell>>
  logit_budget: number; has_budget: boolean
  work: {
    candidates: number; logical_calls: number; transformer_calls: number; readouts: number
    prompt_bytes: number; duplicate_profiles_reused: number; duration_micros: number; accounted_peak_bytes: number
  }
  stats: {
    occupied: number; coverage: number; qd_score: number; mean_elite_quality: number | null
    best_quality: number | null; unique_addresses: number; improved_cells: number; improvements: number
  }
}
type TestBank = {
  condition: string; raw_exact: number; pair_exact: number | null; primary_interval: [number, number]
  controls: Record<'constant' | 'random' | 'position' | 'first_value', { exact: number; pair_exact: number | null } | null>
}
export type AtlasInspection = {
  id: string; ordinal: number; tasks: [string, string][]; validated: boolean
  origin:
    | { kind: 'root' }
    | { kind: 'sample'; distribution: Distribution; seed: number }
    | { kind: 'mutation'; parent_id: string; seed: number }
    | { kind: 'imported'; source: string; name: string }
  independent: { seed: number; rounds: number; comparisons: number; validation: TestBank; held_out: TestBank[] } | null
  profile: {
    output_diversity: number; correct_reaction_rate: number; greedy_entropy: number; output_entropy: number
    answer_mass: number; conditional_accuracy: number; conditional_target_probability: number; input_sensitivity: number
    dominant_byte: number; dominant_output_rate: number; raw_exact: number; pair_exact: number | null
    mean_target_log_probability: number; weight_sparsity: number; outputs: number[]; labels: string[]
    probes: { kind: string; pairs: number; changed_output: number; correct: number; mean_total_variation: number }[]
  }
}
export type AtlasRequest =
  | { op: 'search'; options: SearchOptions }
  | { op: 'restore'; text: string }
  | { op: 'mapping'; suite: AtlasSuite; group: AtlasGroup; title: string; budget: number; limits: AtlasLimits }
  | { op: 'add'; bytes: BabelBytes; name: string }
  | { op: 'inspect' | 'address'; modelId: string }
  | { op: 'resume' | 'pause' | 'stop' | 'archive' }
export type AtlasUpdate = { phase: AtlasPhase; view: AtlasView }
export type AtlasMessage = { id: number; value?: unknown; error?: string } | { update: AtlasUpdate }
