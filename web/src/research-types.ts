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
export type Family = (typeof families)[number]
export type Distribution = (typeof distributions)[number]
export type Method = 'random' | 'structured' | 'hill' | 'evolution'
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
}
export interface Profile {
  family: Family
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
    kind: 'sample' | 'supplied' | 'mutation'
    parent?: number
    seed?: number
    changes?: { index: number; before: number; after: number }[]
  }
  score: Pick<Profile, 'exact_rate' | 'mean_log_probability'>
}
export interface Work {
  models: number
  inference_calls: number
  tasks: number
  target_bytes: number
  cache_hits: number
  elapsed_ms: number
  peak_accounted_bytes: number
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
  | { op: 'pause' | 'resume' | 'stop' }
  | { op: 'readLineage'; text: string }
  | { op: 'import'; text: string }
  | { op: 'cohort'; text: string }
  | { op: 'assess'; text: string; rounds: number; finalists: number; exploratory: boolean; seed: number }
  | { op: 'restore'; text: string; index: number }
