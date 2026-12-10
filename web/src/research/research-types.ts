export const families = [
  'character',
  'pattern',
  'sequence',
  'arithmetic',
  'logic',
  'copy',
  'language',
  'instruction',
] as const
export const distributions = [
  'uniform',
  'seeded',
  'architecture_aware',
  'sparse',
  'layer_specific',
  'v1',
] as const
export const guidedFamilies = ['character', 'copy', 'pattern', 'arithmetic', 'logic', 'combined'] as const
export const frozenScopes = ['full_model', 'frozen_core', 'output_only'] as const
export const frozenBenchmarks = ['character', 'retrieval'] as const
export type FrozenScope = (typeof frozenScopes)[number]
export type FrozenBenchmark = (typeof frozenBenchmarks)[number]
export type FrozenFitness = 'likelihood' | 'answer_mass' | 'conditional_target' | 'pair_exact' | 'sensitivity' | 'combined'
export interface FrozenConfig {
  scope: FrozenScope
  initialization_seed: string
  benchmark: FrozenBenchmark
  mutation_size: { mode: 'relative' } | { mode: 'absolute'; count: number }
  fitness: FrozenFitness
}
export interface FrozenMask {
  version: string
  scope: FrozenScope
  mutable_parameters: number
  frozen_parameters: number
  mutable_tensors: string[]
  frozen_tensors: string[]
}
export interface FrozenMetrics {
  answer_mass: number
  conditional_accuracy: number
  conditional_target_probability: number
  mean_log_answer_mass: number
  mean_log_conditional_target: number
  pair_exact: number | null
  correct_sensitivity: number
  output_entropy: number
  dominant_output_rate: number
}
export interface SensitivityProbe {
  kind: string
  pairs: number
  changed_output: number
  correct: number
  mean_total_variation: number
}
interface FrozenControl { exact: number; pair_exact: number | null }
export interface FrozenReport {
  suite: { condition: string; split: string }
  profile: Profile
  metrics: FrozenMetrics
  sensitivity: SensitivityProbe[]
  matched_base: SensitivityProbe | null
  controls: { constant: FrozenControl; random: FrozenControl; position: FrozenControl; first_value: FrozenControl | null }
  primary_interval: [number, number]
}
export interface FrozenAssessment {
  seed: number
  rounds: number
  comparisons: number
  exploratory: boolean
  validation: FrozenReport
  held_out: FrozenReport[]
}
export const tensorScopes = ['token_embedding', 'position_embedding', 'attention', 'feedforward', 'layer_norm', 'biases', 'output_head', 'block_0', 'block_1'] as const
export type Family = (typeof families)[number]
export type GuidedFamily = (typeof guidedFamilies)[number]
export type ReferenceOrigin = { model_id: string; fp32_weight_hash: string }
export interface SuiteV2 {
  family: GuidedFamily
  partition: 'validation' | 'interpolation' | 'extrapolation'
  seed: number
  rounds: number
}
export interface IndependentResult {
  suite: SuiteV2
  profile: Profile
  exact_ci95: [number, number]
  advantage_over_baseline: number
  qualified: boolean
}
export interface ReferenceResult {
  provenance: { family: GuidedFamily | null; stage: string; fp32_weight_hash: string }
  hex: string
  model_id: string
  fp32: number[]
  q8: number[]
  fp32_logits: number[]
  q8_logits: number[]
  assessment: [IndependentResult, IndependentResult] | null
}
export interface InterventionResult {
  before: Profile
  after: Profile
  hex: string
  changed: number
}
export type Distribution = (typeof distributions)[number]
export type Method = 'random' | 'structured' | 'hill' | 'evolution' | 'adaptive_hill' | 'adaptive_evolution'
  | 'layer_guided' | 'reference_guided'
export interface Mutation {
  method: string
  rate: number
  strength: number
  max_changes: number
  tensors: string[]
}
export interface Config {
  method: Method
  distribution: Distribution
  family: Family
  seed: number
  benchmark_seed: number
  rounds: number
  population: number
  parents: number
  elites: number
  immigrants: number
  generations: number
  patience: number
  max_calls: number
  memory_mib: number
  time_ms: number
  mutation: Mutation
  guided?: { families: GuidedFamily[]; fitness: string; constant_penalty: number; reference?: ReferenceOrigin }
  frozen_core?: FrozenConfig
}
export interface Profile {
  family: Family | GuidedFamily | null
  split: string
  task_count: number
  inference_calls: number
  target_bytes: number
  mean_log_probability: number
  exact_rate: number
  byte_match_rate: number
  repetition_rate: number
  mean_output_entropy: number
  constant_exact_rate: number
  random_exact_rate: number
  shuffled_exact_rate: number
  examples: { seed: number; prompt: string; target: string; generated: number[] }[]
}
export interface NodeRecord {
  id: string
  root: number
  generation: number
  origin: {
    kind: 'seeded' | 'sample' | 'supplied' | 'mutation'
    parent?: number
    seed?: number
    changes?: { index: number; before: number; after: number }[]
  }
  score: Pick<Profile, 'exact_rate' | 'mean_log_probability'> & { fitness?: number; frozen_core?: FrozenMetrics }
}
export interface Work {
  models: number
  inference_calls: number
  tasks: number
  target_bytes: number
  cache_hits: number
  elapsed_ms: number
  peak_accounted_bytes: number
  guided?: { prompt_bytes: number; processed_tokens: number; proposal_micros: number; resumed_calls: number }
  frozen_core?: { transformer_calls: number; readouts: number; cached_readouts: number; mutated_codes: number; mutation_delta_q8: number }
}
export interface Generation {
  generation: number
  members: number
  best: number
  best_exact: number
  mean: number
  calls: number
}
export interface Progress {
  generation: number
  slot: number
  best: NodeRecord['score'] | null
  last_generation: Generation | null
  stop_reason: string | null
  work: Work
  operator_counts?: { attempts: number; improvements: number }[] | null
}
export interface ModelLineage {
  root_id: string
  root_hex: string
  edges: {
    parent_id: string
    model_id: string
    seed: string
    mutation: Mutation
    changes: { index: number; before: number; after: number }[]
  }[]
}
export interface StartingLineage {
  slot: number
  lineage: ModelLineage
}
export interface Archive {
  input_lineages?: StartingLineage[]
  generator_version: string
  format: string
  config: Config
  supplied_hex: string[]
  records: NodeRecord[]
  history: Generation[]
  work: Work
  stop_reason: string
  winner: number | null
  winner_hex: string | null
  discovery: Profile | null
  guided_assessment?: { results: IndependentResult[]; exploratory: boolean; comparisons: number }
  frozen_core?: {
    mask: FrozenMask
    root_id: string
    frozen_before: { tensor: string; sha256: string }[]
    frozen_after: { tensor: string; sha256: string }[] | null
    assessment: FrozenAssessment | null
  }
  assessment: {
    validation: Profile
    held_out: Profile
    exploratory?: boolean
    confirmed: boolean
    finalists: number
  } | null
}
export interface WeightSummary {
  mean: number
  std_dev: number
  min: number
  max: number
  count: number
  zero_fraction: number
  positive_fraction: number
  negative_fraction: number
  boundary_fraction: number
  l1_norm: number
  l2_norm: number
  histogram: number[]
}
export interface WeightStats {
  model: WeightSummary
  tensors: {
    name: string
    layer: string
    group: string
    stats: WeightSummary
    matrix_one_norm: number | null
    matrix_infinity_norm: number | null
  }[]
  layers: { layer: string; stats: WeightSummary }[]
}
export type Request =
  | { op: 'generate'; distribution: Distribution; seed: string }
  | { op: 'weights'; bytes: Uint8Array }
  | { op: 'mutate'; bytes: Uint8Array; mutation: Mutation; seed: string; lineage?: ModelLineage }
  | {
      op: 'benchmark'
      bytes: Uint8Array
      id: string
      families: readonly Family[]
      split: string
      seed: number
      rounds: number
    }
  | { op: 'start'; config: Config; starts: Uint8Array; runtime: string; lineages?: StartingLineage[] }
  | { op: 'pause' | 'resume' | 'stop' | 'checkpoint' }
  | { op: 'resumeCheckpoint'; text: string; runtime: string }
  | { op: 'reference'; bytes: Uint8Array; prompt: string; maxBytes: number; suite?: SuiteV2 }
  | { op: 'intervention'; bytes: Uint8Array; donor: Uint8Array; config: { scope: string; operation: string; family: GuidedFamily; seed: number } }
  | { op: 'tensorScope'; scope: string }
  | { op: 'frozenMask'; scope: FrozenScope }
  | { op: 'assessFrozen'; text: string; seed: number; rounds: number; comparisons: number; exploratory: boolean }
  | { op: 'assessGuided'; text: string; seed: number; comparisons: number; exploratory: boolean }
  | { op: 'readLineage'; text: string }
  | { op: 'import'; text: string }
  | { op: 'cohort'; text: string }
  | { op: 'assess'; text: string; rounds: number; finalists: number; exploratory: boolean; seed: number }
  | { op: 'restore'; text: string; index: number }
