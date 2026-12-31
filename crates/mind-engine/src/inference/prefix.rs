//! Batch readouts that reuse the causal state of exact shared byte prefixes.

use super::{
    CONTEXT_LENGTH, Cache, D, FEEDFORWARD_DIM, VOCAB_SIZE, Weights, causal_attention, embed, gelu,
    layer_norm, normalize_readout,
};
use crate::weights::{BLOCK_TENSORS, EMBEDDING_TENSORS, READOUT_START};
use serde::Serialize;

struct Row {
    ordinal: usize,
    common: usize,
    tokens: Vec<u8>,
}

pub(crate) struct Plan {
    rows: Vec<Row>,
    costs: Work,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Work {
    pub head_readouts: usize,
    pub transformer_paths: usize,
    pub transformer_token_steps: usize,
    pub processed_prompt_bytes: usize,
    pub avoided_prefix_steps: usize,
}

impl std::ops::AddAssign for Work {
    fn add_assign(&mut self, other: Self) {
        self.head_readouts += other.head_readouts;
        self.transformer_paths += other.transformer_paths;
        self.transformer_token_steps += other.transformer_token_steps;
        self.processed_prompt_bytes += other.processed_prompt_bytes;
        self.avoided_prefix_steps += other.avoided_prefix_steps;
    }
}

impl Plan {
    pub(crate) fn new<'a>(prompts: impl Iterator<Item = &'a str>) -> Self {
        let mut rows: Vec<_> = prompts
            .enumerate()
            .map(|(ordinal, prompt)| {
                let bytes = prompt.as_bytes();
                let tail = &bytes[bytes.len().saturating_sub(CONTEXT_LENGTH)..];
                Row {
                    ordinal,
                    common: 0,
                    tokens: if tail.is_empty() {
                        vec![0]
                    } else {
                        tail.into()
                    },
                }
            })
            .collect();
        rows.sort_by(|a, b| a.tokens.cmp(&b.tokens).then(a.ordinal.cmp(&b.ordinal)));
        for i in 1..rows.len() {
            rows[i].common = rows[i - 1]
                .tokens
                .iter()
                .zip(&rows[i].tokens)
                .take_while(|(a, b)| a == b)
                .count();
        }
        let positions = rows.iter().map(|r| r.tokens.len() - r.common).sum();
        let costs = Work {
            head_readouts: 0,
            transformer_paths: rows.iter().filter(|r| r.tokens.len() > r.common).count(),
            transformer_token_steps: positions,
            processed_prompt_bytes: positions,
            avoided_prefix_steps: rows.iter().map(|r| r.common).sum(),
        };
        Self { rows, costs }
    }

    pub(crate) fn work(&self) -> Work {
        self.costs
    }
}

pub(crate) struct Scratch {
    cache: Cache,
    blocks: Vec<Block>,
    layer_output: Box<[[f32; D]]>,
    outputs: Vec<[f32; D]>,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            cache: Cache::new(),
            blocks: (0..crate::BLOCKS).map(|_| Block::default()).collect(),
            layer_output: vec![[0.0; D]; CONTEXT_LENGTH].into_boxed_slice(),
            outputs: Vec::new(),
        }
    }

    pub(crate) fn run(&mut self, plan: &Plan, weights: &Weights) -> &[[f32; D]] {
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let at = EMBEDDING_TENSORS + i * BLOCK_TENSORS;
            block.qkv.load(&weights.0[at]);
            block.out.load(&weights.0[at + 2]);
            block.ff1.load(&weights.0[at + 4]);
            block.ff2.load(&weights.0[at + 6]);
        }
        self.outputs.resize(plan.rows.len(), [0.0; D]);
        for row in &plan.rows {
            for (position, &byte) in row.tokens.iter().enumerate().skip(row.common) {
                let mut hidden = embed(weights, byte, position);
                for (i, (cache, block)) in
                    self.cache.layers.iter_mut().zip(&self.blocks).enumerate()
                {
                    let at = EMBEDDING_TENSORS + i * BLOCK_TENSORS;
                    let tensors = &weights.0[at..at + BLOCK_TENSORS];
                    let normalized = layer_norm(&hidden, &tensors[8], &tensors[9]);
                    let qkv = block.qkv.apply(&normalized, &tensors[1]);
                    cache.keys[position].copy_from_slice(&qkv[D..2 * D]);
                    cache.values[position].copy_from_slice(&qkv[2 * D..]);
                    let projected = block
                        .out
                        .apply(&causal_attention(&qkv[..D], cache, position), &tensors[3]);
                    for j in 0..D {
                        hidden[j] += projected[j];
                    }
                    let normalized = layer_norm(&hidden, &tensors[10], &tensors[11]);
                    let activated = block.ff1.apply(&normalized, &tensors[5]).map(gelu);
                    let projected = block.ff2.apply(&activated, &tensors[7]);
                    for j in 0..D {
                        hidden[j] += projected[j];
                    }
                }
                self.layer_output[position] = hidden;
            }
            self.outputs[row.ordinal] =
                normalize_readout(weights, &self.layer_output[row.tokens.len() - 1]);
        }
        &self.outputs
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        self.cache.layers.len() * size_of::<super::LayerCache>()
            + (self.layer_output.len() + self.outputs.capacity()) * size_of::<[f32; D]>()
            + self
                .blocks
                .iter()
                .map(|b| b.qkv.bytes() + b.out.bytes() + b.ff1.bytes() + b.ff2.bytes())
                .sum::<usize>()
    }
}

#[derive(Default)]
struct Block {
    qkv: Matrix<{ 3 * D }>,
    out: Matrix<D>,
    ff1: Matrix<FEEDFORWARD_DIM>,
    ff2: Matrix<D>,
}

#[derive(Default)]
struct Matrix<const O: usize>(Vec<f32>);

impl<const O: usize> Matrix<O> {
    fn load(&mut self, rows: &[f32]) {
        let inputs = rows.len() / O;
        self.0.resize(rows.len(), 0.0);
        for (i, row) in rows.chunks_exact(inputs).enumerate() {
            for (j, &weight) in row.iter().enumerate() {
                self.0[j * O + i] = weight;
            }
        }
    }

    fn apply(&self, input: &[f32], bias: &[f32]) -> [f32; O] {
        let mut output = [0.0; O];
        // Independent output lanes can vectorize while each dot product keeps its original order.
        for (&value, column) in input.iter().zip(self.0.chunks_exact(O)) {
            for (sum, &weight) in output.iter_mut().zip(column) {
                *sum += value * weight;
            }
        }
        for (sum, &bias) in output.iter_mut().zip(bias) {
            *sum += bias;
        }
        output
    }

    fn bytes(&self) -> usize {
        self.0.capacity() * size_of::<f32>()
    }
}

#[derive(Default)]
pub(crate) struct Head(Matrix<VOCAB_SIZE>);

impl Head {
    pub(crate) fn load(&mut self, weights: &Weights) {
        self.0.load(&weights.0[READOUT_START + 2]);
    }

    pub(crate) fn logits(&self, weights: &Weights, input: &[f32; D]) -> [f32; VOCAB_SIZE] {
        self.0.apply(input, &weights.0[READOUT_START + 3])
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        self.0.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babel::BabelAddress;
    use crate::inference::{DecodeContext, project_readout};

    #[test]
    fn shared_prefixes_keep_all_logits_bit_exact_after_reordering_and_weight_changes() {
        let long = "x".repeat(234) + "b";
        let rows = [
            "same!", "", "x", "abcdef", "abc", "same!", "xz", &long, "abcβ", "qq",
        ];
        let plan = Plan::new(rows.into_iter());
        assert!(plan.work().avoided_prefix_steps > 0);
        assert!(plan.work().transformer_paths < rows.len());
        let mut scratch = Scratch::new();
        let mut head = Head::default();
        let mut original = DecodeContext::new();
        for seed in [226, 7] {
            let q8 = BabelAddress::seeded(seed, 0).decode();
            let fp32 = crate::generate_weights(seed);
            for weights in [&q8, &fp32] {
                head.load(weights);
                for (tokens, hidden) in rows.iter().zip(scratch.run(&plan, weights)) {
                    original.start(tokens);
                    assert_eq!(
                        project_readout(weights, hidden).map(f32::to_bits),
                        original.logits(weights).map(f32::to_bits)
                    );
                    assert_eq!(
                        head.logits(weights, hidden).map(f32::to_bits),
                        original.logits(weights).map(f32::to_bits)
                    );
                }
            }
        }
    }
}
