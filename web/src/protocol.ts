export interface MatrixInfo {
  name: string
  rows: number
  columns: number
}

export type ByteLogits = Float32Array<ArrayBuffer>

export interface Statistics {
  address: string
  weight_hash: string
  parameter_count: number
  blocks: number
  heads: number
  embedding_dim: number
  feedforward_dim: number
  context_length: number
  vocabulary_size: number
  matrices: MatrixInfo[]
}

export type Request =
  | { type: 'load'; id: number; address: string }
  | { type: 'import'; id: number; bytes: Uint8Array<ArrayBuffer> }
  | { type: 'run'; id: number; modelId: number; prompt: string; byteLimit: number; validUtf8: boolean }
  | { type: 'stop'; id: number }
  | { type: 'weights'; id: number; modelId: number; name: string }
  | { type: 'export'; id: number; modelId: number }

export type Reply =
  | { type: 'model'; id: number; stats: Statistics }
  | { type: 'progress'; id: number; bytes: Uint8Array<ArrayBuffer>; logits: ByteLogits[]; elapsed: number }
  | { type: 'finished'; id: number; elapsed: number; stopped: boolean }
  | { type: 'weights'; id: number; name: string; values: Float32Array<ArrayBuffer> }
  | { type: 'export'; id: number; bytes: Uint8Array<ArrayBuffer> }
  | { type: 'error'; id: number; operation: Request['type']; message: string }
