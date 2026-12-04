use sha2::{Digest, Sha256};

use crate::rng::NumpyRng;
use crate::{BLOCKS, CONTEXT_LENGTH, EMBEDDING_DIM, FEEDFORWARD_DIM, VOCAB_SIZE};

const D: usize = EMBEDDING_DIM;
const F: usize = FEEDFORWARD_DIM;
pub(crate) const BLOCK_TENSORS: usize = 12;
pub(crate) const EMBEDDING_TENSORS: usize = 2;
pub(crate) const READOUT_START: usize = EMBEDDING_TENSORS + BLOCKS * BLOCK_TENSORS;

#[derive(Clone, Copy)]
pub(crate) struct TensorSpec {
    pub name: &'static str,
    pub shape: &'static [usize],
}

const fn tensor(name: &'static str, shape: &'static [usize]) -> TensorSpec {
    TensorSpec { name, shape }
}

macro_rules! block_specs {
    ($prefix:literal) => {
        [
            tensor(concat!($prefix, "self_attn.in_proj_weight"), &[3 * D, D]),
            tensor(concat!($prefix, "self_attn.in_proj_bias"), &[3 * D]),
            tensor(concat!($prefix, "self_attn.out_proj.weight"), &[D, D]),
            tensor(concat!($prefix, "self_attn.out_proj.bias"), &[D]),
            tensor(concat!($prefix, "linear1.weight"), &[F, D]),
            tensor(concat!($prefix, "linear1.bias"), &[F]),
            tensor(concat!($prefix, "linear2.weight"), &[D, F]),
            tensor(concat!($prefix, "linear2.bias"), &[D]),
            tensor(concat!($prefix, "norm1.weight"), &[D]),
            tensor(concat!($prefix, "norm1.bias"), &[D]),
            tensor(concat!($prefix, "norm2.weight"), &[D]),
            tensor(concat!($prefix, "norm2.bias"), &[D]),
        ]
    };
}

// Keep PyTorch's named_parameters insertion order for the RNG stream.
pub(crate) const SPECS: [TensorSpec; READOUT_START + 4] = {
    let mut specs = [tensor("", &[]); READOUT_START + 4];
    specs[0] = tensor("token_embedding.weight", &[VOCAB_SIZE, D]);
    specs[1] = tensor("position_embedding.weight", &[CONTEXT_LENGTH, D]);
    let blocks = [
        block_specs!("blocks.layers.0."),
        block_specs!("blocks.layers.1."),
    ];
    let mut layer = 0;
    while layer < blocks.len() {
        let mut index = 0;
        while index < BLOCK_TENSORS {
            specs[EMBEDDING_TENSORS + layer * BLOCK_TENSORS + index] = blocks[layer][index];
            index += 1;
        }
        layer += 1;
    }
    specs[READOUT_START] = tensor("blocks.norm.weight", &[D]);
    specs[READOUT_START + 1] = tensor("blocks.norm.bias", &[D]);
    specs[READOUT_START + 2] = tensor("byte_head.weight", &[VOCAB_SIZE, D]);
    specs[READOUT_START + 3] = tensor("byte_head.bias", &[VOCAB_SIZE]);
    specs
};

pub struct Weights(pub(crate) [Vec<f32>; SPECS.len()]);

pub fn generate_weights(address: u64) -> Weights {
    let mut weights = Weights(std::array::from_fn(|_| Vec::new()));
    weights.regenerate(address);
    weights
}

pub(crate) fn le_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

impl Weights {
    pub(crate) fn regenerate(&mut self, address: u64) {
        let mut rng = NumpyRng::new(address);
        for (index, (values, spec)) in self.0.iter_mut().zip(SPECS).enumerate() {
            values.clear();
            match *spec.shape {
                [rows, columns] if index < EMBEDDING_TENSORS => {
                    values.extend((0..rows * columns).map(|_| rng.normal(0.02)));
                }
                [rows, columns] => {
                    let bound = (6.0 / (rows + columns) as f64).sqrt();
                    values.extend((0..rows * columns).map(|_| rng.uniform(bound)));
                }
                [size] => values.resize(size, f32::from(spec.name.ends_with(".weight"))),
                _ => unreachable!("parameter shapes are defined by SPECS"),
            }
        }
    }

    pub fn hash_weights(&self) -> String {
        let mut sorted = std::array::from_fn::<_, { SPECS.len() }, _>(|index| index);
        sorted.sort_unstable_by_key(|&index| SPECS[index].name);
        let mut digest = Sha256::new();
        for index in sorted {
            let spec = SPECS[index];
            let shape = match *spec.shape {
                [rows, columns] => format!("({rows}, {columns})"),
                [size] => format!("({size},)"),
                _ => unreachable!("parameter shapes are defined by SPECS"),
            };
            digest.update(format!("{} <f4 {}\n", spec.name, shape).as_bytes());
            digest.update(le_bytes(&self.0[index]));
        }
        format!("{:x}", digest.finalize())
    }
}
