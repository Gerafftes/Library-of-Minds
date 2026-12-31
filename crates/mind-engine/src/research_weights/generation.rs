use serde::{Deserialize, Serialize};

use crate::babel::{BabelAddress, encode_weights, quantize_value, scale};
use crate::rng::NumpyRng;
use crate::weights::{SPECS, generate_weights};

use super::{TensorGroup, TensorInfo, tensor_catalog};

pub const DISTRIBUTION_VERSION: &str = "research-distributions-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Distribution {
    Uniform,
    Seeded,
    ArchitectureAware,
    Sparse,
    LayerSpecific,
    V1,
}

pub fn generate(distribution: Distribution, seed: u64) -> BabelAddress {
    match distribution {
        Distribution::Seeded => BabelAddress::seeded(seed, 0),
        Distribution::V1 => encode_weights(&generate_weights(seed)),
        Distribution::Uniform => {
            let mut rng = NumpyRng::new(seed);
            let mut address = BabelAddress::zero();
            for chunk in address.as_mut_bytes().chunks_exact_mut(8) {
                chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
            }
            address
        }
        Distribution::ArchitectureAware | Distribution::Sparse | Distribution::LayerSpecific => {
            let mut rng = NumpyRng::new(seed);
            let mut address = BabelAddress::zero();
            for (index, tensor) in tensor_catalog().iter().enumerate() {
                let sampler = sampler(tensor, distribution);
                let scale = scale(index, SPECS[index]);
                let bytes = &mut address.as_mut_bytes()[tensor.range()];
                match sampler {
                    Sampler::Constant(value) => bytes.fill(quantize_value(value, scale).0 as u8),
                    Sampler::Normal { mean, sigma } => {
                        for code in bytes {
                            *code = quantize_value(mean + rng.normal(sigma), scale).0 as u8;
                        }
                    }
                    Sampler::Uniform(bound) => {
                        for code in bytes {
                            *code = quantize_value(rng.uniform(bound), scale).0 as u8;
                        }
                    }
                }
            }
            if distribution == Distribution::Sparse {
                // Independent mask preserves each unmasked architecture-aware weight exactly.
                let mut mask = NumpyRng::new(seed ^ 0x7370_6172_7365_2d31);
                for tensor in tensor_catalog().iter().filter(|t| t.shape.len() == 2) {
                    for codes in address.as_mut_bytes()[tensor.range()].chunks_mut(32) {
                        let mut bits = mask.next_u64();
                        for code in codes {
                            if bits & 3 != 0 {
                                *code = 0;
                            }
                            bits >>= 2;
                        }
                    }
                }
            }
            address
        }
    }
}

enum Sampler {
    Constant(f32),
    Normal { mean: f32, sigma: f64 },
    Uniform(f64),
}

fn sampler(tensor: &TensorInfo, distribution: Distribution) -> Sampler {
    let layer_specific = distribution == Distribution::LayerSpecific;
    if tensor.is_bias {
        return if layer_specific {
            let sigma = if tensor.group == TensorGroup::LayerNorm {
                0.005
            } else {
                0.01
            };
            Sampler::Normal { mean: 0.0, sigma }
        } else {
            Sampler::Constant(0.0)
        };
    }
    if tensor.group == TensorGroup::LayerNorm {
        return if layer_specific {
            Sampler::Normal {
                mean: 1.0,
                sigma: 0.04,
            }
        } else {
            Sampler::Constant(1.0)
        };
    }
    let [rows, columns] = *tensor.shape else {
        unreachable!("matrix tensor")
    };
    if tensor.group == TensorGroup::Embedding {
        return Sampler::Normal {
            mean: 0.0,
            sigma: if layer_specific { 0.012 } else { 0.02 },
        };
    }
    if !layer_specific {
        return Sampler::Normal {
            mean: 0.0,
            sigma: (2.0 / (rows + columns) as f64).sqrt(),
        };
    }
    let fan_in = columns as f64;
    match tensor.group {
        TensorGroup::Attention => Sampler::Uniform(0.75 * (3.0 / fan_in).sqrt()),
        TensorGroup::FeedForward => Sampler::Normal {
            mean: 0.0,
            sigma: (1.0 / fan_in).sqrt(),
        },
        TensorGroup::Readout => Sampler::Uniform((1.0 / fan_in).sqrt()),
        _ => unreachable!("embedding and LayerNorm handled above"),
    }
}
