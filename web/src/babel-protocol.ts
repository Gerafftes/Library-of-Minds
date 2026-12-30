import type { BabelBytes } from './babel-address'
import type { ByteLogits, MatrixInfo } from './protocol'

export interface BabelMetadata {
  address_version: string
  model_id: string
  weight_hash: string
  address_bytes: number
  parameter_count: number
  address_preview: string
  matrices: MatrixInfo[]
  conversion?: { source_address: string; mae: number; rmse: number; max_abs_error: number; saturated: number }
}

export interface BabelComparison {
  original_bytes: number[]
  converted_bytes: number[]
  matching_prefix_bytes: number
  matching_bytes: number
  logit_mae: number
  logit_rmse: number
  logit_max_abs_error: number
}

export type BabelLoad =
  | { kind: 'random' | 'previous' | 'next' }
  | { kind: 'seeded' | 'convert'; value: string }
  | { kind: 'raw'; bytes: BabelBytes }

export type BabelRequest =
  | ({ type: 'load'; id: number } & BabelLoad)
  | { type: 'run'; id: number; modelId: number; prompt: string; byteLimit: number; validUtf8: boolean }
  | { type: 'stop'; id: number }
  | { type: 'weights'; id: number; modelId: number; name: string; q8: boolean }
  | { type: 'export'; id: number; modelId: number; format: 'babel' | 'hex' }
  | { type: 'compare'; id: number; modelId: number; prompt: string; byteLimit: number }

export type BabelReply =
  | { type: 'model'; id: number; metadata: BabelMetadata; address: BabelBytes; histogram: Uint32Array<ArrayBuffer> }
  | { type: 'progress'; id: number; bytes: BabelBytes; logits: ByteLogits[] }
  | { type: 'finished'; id: number; stopped: boolean }
  | { type: 'weights'; id: number; name: string; values: Float32Array<ArrayBuffer> }
  | { type: 'export'; id: number; format: 'babel' | 'hex'; bytes: BabelBytes }
  | { type: 'compare'; id: number; comparison: BabelComparison }
  | { type: 'error'; id: number; message: string }
