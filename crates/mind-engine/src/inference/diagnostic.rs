//! Opt-in snapshots from the original causal inference kernels.

use super::{Cache, ContextError, D, embed, normalize_readout, project_readout};
use crate::babel::BabelMind;
use crate::{CONTEXT_LENGTH, Mind, VOCAB_SIZE, Weights};

pub const TAPS: [&str; 6] = [
    "token_embedding",
    "position_embedding",
    "input",
    "block_1",
    "block_2",
    "pre_head",
];

pub type HiddenState = [[f32; D]; TAPS.len()];

pub struct HiddenStateExplorer<'a> {
    weights: &'a Weights,
    first_block: Cache,
    full: Cache,
}

impl<'a> HiddenStateExplorer<'a> {
    pub fn from_fp32(model: &'a Mind) -> Self {
        Self::new(&model.weights)
    }

    pub fn from_q8(model: &'a BabelMind) -> Self {
        Self::new(&model.weights)
    }

    fn new(weights: &'a Weights) -> Self {
        // A one-layer cache exposes block one through the same advance kernel as the full cache.
        let full = Cache::new();
        let mut first_block = Cache::new();
        let mut layers = first_block.layers.into_vec();
        layers.truncate(1);
        first_block.layers = layers.into_boxed_slice();
        Self {
            weights,
            first_block,
            full,
        }
    }

    /// Return one snapshot per input byte at the six taps named in `TAPS`.
    pub fn trace(&mut self, tokens: &[u8]) -> Result<Vec<HiddenState>, ContextError> {
        if tokens.is_empty() || tokens.len() > CONTEXT_LENGTH {
            return Err(ContextError);
        }
        let weights = self.weights;
        Ok(tokens
            .iter()
            .enumerate()
            .map(|(position, &token)| {
                let offset = usize::from(token) * D;
                let token_embedding = std::array::from_fn(|i| weights.0[0][offset + i]);
                let position_embedding = std::array::from_fn(|i| weights.0[1][position * D + i]);
                let input = embed(weights, token, position);
                let block_1 = self.first_block.advance(weights, token, position);
                let block_2 = self.full.advance(weights, token, position);
                let pre_head = normalize_readout(weights, &block_2);
                [
                    token_embedding,
                    position_embedding,
                    input,
                    block_1,
                    block_2,
                    pre_head,
                ]
            })
            .collect())
    }
    /// Run the original byte head on a captured or intervened pre-head vector.
    pub fn head_logits(&self, pre_head: &[f32; D]) -> [f32; VOCAB_SIZE] {
        project_readout(self.weights, pre_head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babel::{BabelAddress, BabelMind};
    use crate::create_model;

    #[test]
    fn diagnostic_head_is_bit_exact_on_regular_forward_and_reused_contexts() {
        let fp32 = create_model(226);
        let address = BabelAddress::seeded(73, 1);
        let q8 = BabelMind::new(address);
        let mut fp32_explorer = HiddenStateExplorer::from_fp32(&fp32);
        let mut q8_explorer = HiddenStateExplorer::from_q8(&q8);
        let full = std::array::from_fn::<_, CONTEXT_LENGTH, _>(|i| i as u8);
        for tokens in [&full[..], &[255][..], b"e74d|B=", b"e74d|B="] {
            for (explorer, original) in [
                (&mut fp32_explorer, fp32.forward(tokens).unwrap()),
                (&mut q8_explorer, q8.forward(tokens).unwrap()),
            ] {
                let trace = explorer.trace(tokens).unwrap();
                for (state, expected) in trace.iter().zip(original) {
                    let [token, position, input, block_1, block_2, pre_head] = state;
                    assert_eq!(
                        (*input).map(f32::to_bits),
                        std::array::from_fn(|i| (token[i] + position[i]).to_bits())
                    );
                    assert_ne!(block_1, block_2);
                    assert_eq!(
                        explorer.head_logits(pre_head).map(f32::to_bits),
                        expected.map(f32::to_bits)
                    );
                }
            }
        }
        assert!(q8_explorer.trace(&[]).is_err());
        assert!(q8_explorer.trace(&[0; CONTEXT_LENGTH + 1]).is_err());
    }
}
