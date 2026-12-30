use std::fmt;

pub mod diagnostic;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod prefix;

use crate::tokenizer::{Utf8Constraint, greedy};
use crate::weights::{BLOCK_TENSORS, EMBEDDING_TENSORS, READOUT_START};
use crate::{
    BLOCKS, CONTEXT_LENGTH, EMBEDDING_DIM, FEEDFORWARD_DIM, HEADS, Mind, VOCAB_SIZE, Weights,
};

const D: usize = EMBEDDING_DIM;
const HEAD_WIDTH: usize = D / HEADS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextError;

impl fmt::Display for ContextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Forward expects 1 to {CONTEXT_LENGTH} context bytes."
        )
    }
}

impl std::error::Error for ContextError {}

struct LayerCache {
    keys: [[f32; D]; CONTEXT_LENGTH],
    values: [[f32; D]; CONTEXT_LENGTH],
}

struct Cache {
    layers: Box<[LayerCache]>,
}

impl Cache {
    fn new() -> Self {
        Self {
            layers: (0..BLOCKS)
                .map(|_| LayerCache {
                    keys: [[0.0; D]; CONTEXT_LENGTH],
                    values: [[0.0; D]; CONTEXT_LENGTH],
                })
                .collect(),
        }
    }

    fn advance(&mut self, weights: &Weights, token: u8, position: usize) -> [f32; D] {
        let tensors = &weights.0;
        let mut hidden = embed(weights, token, position);

        for (index, cache) in self.layers.iter_mut().enumerate() {
            let start = EMBEDDING_TENSORS + index * BLOCK_TENSORS;
            let [
                qkv_weight,
                qkv_bias,
                output_weight,
                output_bias,
                ff1_weight,
                ff1_bias,
                ff2_weight,
                ff2_bias,
                norm1_scale,
                norm1_bias,
                norm2_scale,
                norm2_bias,
            ] = &tensors[start..start + BLOCK_TENSORS]
            else {
                unreachable!("block tensor layout is fixed");
            };
            let normalized = layer_norm(&hidden, norm1_scale, norm1_bias);
            let qkv = linear::<{ 3 * D }>(&normalized, qkv_weight, qkv_bias);
            let (query, key_value) = qkv.split_at(D);
            cache.keys[position].copy_from_slice(&key_value[..D]);
            cache.values[position].copy_from_slice(&key_value[D..]);
            let attention = causal_attention(query, cache, position);
            let projected = linear::<D>(&attention, output_weight, output_bias);
            for i in 0..D {
                hidden[i] += projected[i];
            }
            let normalized = layer_norm(&hidden, norm2_scale, norm2_bias);
            let activated = linear::<FEEDFORWARD_DIM>(&normalized, ff1_weight, ff1_bias).map(gelu);
            let projected = linear::<D>(&activated, ff2_weight, ff2_bias);
            for i in 0..D {
                hidden[i] += projected[i];
            }
        }
        hidden
    }
}

fn embed(weights: &Weights, token: u8, position: usize) -> [f32; D] {
    let tensors = &weights.0;
    let start = usize::from(token) * D;
    std::array::from_fn(|i| tensors[0][start + i] + tensors[1][position * D + i])
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn no_core_logits(
    weights: &Weights,
    tokens: &[u8],
) -> Result<[f32; VOCAB_SIZE], ContextError> {
    if tokens.is_empty() || tokens.len() > CONTEXT_LENGTH {
        return Err(ContextError);
    }
    let position = tokens.len() - 1;
    Ok(readout(
        weights,
        &embed(weights, tokens[position], position),
    ))
}

pub(crate) struct DecodeContext {
    cache: Cache,
    context: [u8; CONTEXT_LENGTH],
    length: usize,
    prepared: usize,
}

impl DecodeContext {
    pub(crate) fn new() -> Self {
        Self {
            cache: Cache::new(),
            context: [0; CONTEXT_LENGTH],
            length: 0,
            prepared: 0,
        }
    }

    pub(crate) fn start(&mut self, prompt: &str) {
        let bytes = prompt.as_bytes();
        let tail = &bytes[bytes.len().saturating_sub(CONTEXT_LENGTH)..];
        self.context[..tail.len()].copy_from_slice(tail);
        if tail.is_empty() {
            self.context[0] = 0;
        }
        self.length = tail.len().max(1);
        self.prepared = 0;
    }

    pub(crate) fn logits(&mut self, weights: &Weights) -> [f32; VOCAB_SIZE] {
        project_readout(weights, &self.readout_input(weights))
    }

    pub(crate) fn readout_input(&mut self, weights: &Weights) -> [f32; D] {
        let mut hidden = [0.0; D];
        for position in self.prepared..self.length {
            hidden = self
                .cache
                .advance(weights, self.context[position], position);
        }
        normalize_readout(weights, &hidden)
    }

    pub(crate) fn push(&mut self, token: u8) {
        if self.length < CONTEXT_LENGTH {
            self.prepared = self.length;
            self.context[self.length] = token;
            self.length += 1;
        } else {
            self.context.copy_within(1.., 0);
            self.context[CONTEXT_LENGTH - 1] = token;
            // Every retained token moves to a different learned absolute position.
            self.prepared = 0;
        }
    }
}

pub(crate) struct Generation {
    context: DecodeContext,
    left: usize,
    constraint: Option<Utf8Constraint>,
}

impl Generation {
    pub(crate) fn new() -> Self {
        Self {
            context: DecodeContext::new(),
            left: 0,
            constraint: None,
        }
    }

    pub(crate) fn start(&mut self, prompt: &str, max_bytes: usize, valid_utf8: bool) {
        self.context.start(prompt);
        self.left = max_bytes;
        self.constraint = valid_utf8.then(Utf8Constraint::default);
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn stop(&mut self) {
        self.left = 0;
    }

    pub(crate) fn step(&mut self, weights: &Weights) -> Option<u8> {
        self.step_with_logits(weights).map(|(byte, _)| byte)
    }

    pub(crate) fn step_with_logits(
        &mut self,
        weights: &Weights,
    ) -> Option<(u8, [f32; VOCAB_SIZE])> {
        if self.left == 0 {
            return None;
        }
        let mut logits = self.context.logits(weights);
        let token = match &mut self.constraint {
            Some(utf8) => utf8.select(&mut logits, self.left),
            None => greedy(&logits, 0..=u8::MAX),
        };
        self.left -= 1;
        self.context.push(token);
        Some((token, logits))
    }
}

impl Mind {
    /// Return all 256 logits for every position of one causal byte sequence.
    pub fn forward(&self, tokens: &[u8]) -> Result<Vec<[f32; VOCAB_SIZE]>, ContextError> {
        forward(&self.weights, tokens)
    }

    pub fn generate_text(&self, prompt: &str, max_bytes: usize, valid_utf8: bool) -> Vec<u8> {
        generate_text(&self.weights, prompt, max_bytes, valid_utf8)
    }
}

pub(crate) fn forward(
    weights: &Weights,
    tokens: &[u8],
) -> Result<Vec<[f32; VOCAB_SIZE]>, ContextError> {
    if tokens.is_empty() || tokens.len() > CONTEXT_LENGTH {
        return Err(ContextError);
    }
    let mut cache = Cache::new();
    Ok(tokens
        .iter()
        .enumerate()
        .map(|(position, &token)| readout(weights, &cache.advance(weights, token, position)))
        .collect())
}

pub(crate) fn generate_text(
    weights: &Weights,
    prompt: &str,
    max_bytes: usize,
    valid_utf8: bool,
) -> Vec<u8> {
    let mut generation = Generation::new();
    generation.start(prompt, max_bytes, valid_utf8);
    std::iter::from_fn(|| generation.step(weights)).collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .fold(0.0, |sum, (&a, &b)| sum + a * b)
}

fn linear<const O: usize>(input: &[f32], weights: &[f32], bias: &[f32]) -> [f32; O] {
    let mut output = [0.0; O];
    for ((value, row), bias) in output
        .iter_mut()
        .zip(weights.chunks_exact(input.len()))
        .zip(bias)
    {
        *value = dot(input, row) + bias;
    }
    output
}

fn layer_norm(input: &[f32; D], scale: &[f32], bias: &[f32]) -> [f32; D] {
    let mean = input.iter().sum::<f32>() / D as f32;
    let variance = input
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f32>()
        / D as f32;
    let reciprocal = (variance + 1e-5).sqrt().recip();
    std::array::from_fn(|i| (input[i] - mean) * reciprocal * scale[i] + bias[i])
}

fn causal_attention(query: &[f32], cache: &LayerCache, position: usize) -> [f32; D] {
    let mut output = [0.0; D];
    let mut scratch = [0.0; CONTEXT_LENGTH];
    let scores = &mut scratch[..=position];
    let scale = (HEAD_WIDTH as f32).sqrt().recip();
    for start in (0..D).step_by(HEAD_WIDTH) {
        let end = start + HEAD_WIDTH;
        let mut max = f32::NEG_INFINITY;
        for (score, key) in scores.iter_mut().zip(&cache.keys) {
            *score = dot(&query[start..end], &key[start..end]) * scale;
            max = max.max(*score);
        }
        let mut denominator = 0.0;
        for score in scores.iter_mut() {
            *score = libm::expf(*score - max);
            denominator += *score;
        }
        for (&score, value) in scores.iter().zip(&cache.values) {
            let probability = score / denominator;
            for (output, value) in output[start..end].iter_mut().zip(&value[start..end]) {
                *output += probability * value;
            }
        }
    }
    output
}

fn gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + libm::erff(value * std::f32::consts::FRAC_1_SQRT_2))
}

fn readout(weights: &Weights, hidden: &[f32; D]) -> [f32; VOCAB_SIZE] {
    project_readout(weights, &normalize_readout(weights, hidden))
}

fn normalize_readout(weights: &Weights, hidden: &[f32; D]) -> [f32; D] {
    let tensors = &weights.0;
    layer_norm(hidden, &tensors[READOUT_START], &tensors[READOUT_START + 1])
}

pub(crate) fn project_readout(weights: &Weights, normalized: &[f32; D]) -> [f32; VOCAB_SIZE] {
    let tensors = &weights.0;
    linear(
        normalized,
        &tensors[READOUT_START + 2],
        &tensors[READOUT_START + 3],
    )
}
