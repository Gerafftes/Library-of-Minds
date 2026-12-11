use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::babel::{ADDRESS_BYTES, BabelAddress};
use crate::rng::{SPLITMIX_GAMMA, splitmix_finalize};

use super::{TensorGroup, TensorInfo, tensor_catalog};

pub const MUTATION_VERSION: &str = "signed-q8-mutation-v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutationMethod {
    Single,
    #[default]
    Multiple,
    Layer,
    Bias,
    LayerNorm,
    Sparsity,
    Tensor,
    Block,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MutationConfig {
    pub method: MutationMethod,
    pub rate: f64,
    pub strength: u8,
    pub max_changes: usize,
    pub tensors: Vec<String>,
}

impl Default for MutationConfig {
    fn default() -> Self {
        Self {
            method: MutationMethod::Multiple,
            rate: 0.001,
            strength: 8,
            max_changes: ADDRESS_BYTES,
            tensors: Vec::new(),
        }
    }
}

impl MutationConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.rate.is_finite() || self.rate <= 0.0 || self.rate > 1.0 {
            return Err(
                "Mutation rate must be a fraction greater than zero and at most one.".into(),
            );
        }
        if self.strength == 0 {
            return Err("Mutation strength must be at least one signed Q8 unit.".into());
        }
        if !(1..=ADDRESS_BYTES).contains(&self.max_changes) {
            return Err(format!(
                "Maximum changes must be between 1 and {ADDRESS_BYTES}."
            ));
        }
        for name in &self.tensors {
            if !tensor_catalog().iter().any(|tensor| tensor.name == name) {
                return Err(format!("Unknown tensor: {name}"));
            }
        }
        if !tensor_catalog().iter().any(|t| self.includes(t)) {
            return Err("No selected tensor supports this mutation method.".into());
        }
        Ok(())
    }

    fn includes(&self, tensor: &TensorInfo) -> bool {
        let matches_method = match self.method {
            MutationMethod::Bias => tensor.is_bias,
            MutationMethod::LayerNorm => tensor.group == TensorGroup::LayerNorm,
            _ => true,
        };
        matches_method && (self.tensors.is_empty() || self.tensors.iter().any(|t| t == tensor.name))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub index: usize,
    pub before: i8,
    pub after: i8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct ProjectionAudit {
    pub requested_q8_l1: f64,
    pub rounded_sites: usize,
    pub rounded_to_zero: usize,
    pub clipped_sites: usize,
    pub reflected_sites: usize,
}

struct MutationRng(u64);

impl MutationRng {
    /// Rejection avoids bias when the number of choices does not divide 2^64.
    fn below(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            self.0 = self.0.wrapping_add(SPLITMIX_GAMMA);
            let value = splitmix_finalize(self.0);
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }
}

pub fn mutate(
    parent: &BabelAddress,
    config: &MutationConfig,
    seed: u64,
) -> Result<(BabelAddress, Vec<Change>), String> {
    try_mutate(parent, config, seed)?.ok_or_else(|| {
        "No selected nonzero Q8 value can reach zero within the mutation strength.".into()
    })
}

pub(crate) fn try_mutate(
    parent: &BabelAddress,
    config: &MutationConfig,
    seed: u64,
) -> Result<Option<(BabelAddress, Vec<Change>)>, String> {
    Ok(draw_mutation(parent, config, seed)?.map(|(child, changes, _)| (child, changes)))
}

pub fn mutate_audited(
    parent: &BabelAddress,
    config: &MutationConfig,
    seed: u64,
) -> Result<(BabelAddress, Vec<Change>, ProjectionAudit), String> {
    draw_mutation(parent, config, seed)?.ok_or_else(|| {
        "No selected nonzero Q8 value can reach zero within the mutation strength.".into()
    })
}

type MutationDraw = (BabelAddress, Vec<Change>, ProjectionAudit);

fn draw_mutation(
    parent: &BabelAddress,
    config: &MutationConfig,
    seed: u64,
) -> Result<Option<MutationDraw>, String> {
    config.validate()?;
    let mut rng = MutationRng(seed);
    let mut selected: Vec<_> = tensor_catalog()
        .iter()
        .filter(|t| config.includes(t))
        .collect();
    if config.method == MutationMethod::Layer {
        let mut layers: Vec<_> = selected.iter().map(|t| t.layer).collect();
        layers.dedup(); // canonical order keeps a layer's tensors together
        let layer = layers[rng.below(layers.len())];
        selected.retain(|t| t.layer == layer);
    }
    if matches!(
        config.method,
        MutationMethod::Tensor | MutationMethod::Block
    ) {
        let tensor = selected[rng.below(selected.len())];
        selected.clear();
        selected.push(tensor);
    }
    let scope: usize = selected.iter().map(|t| t.count).sum();
    let requested = match config.method {
        MutationMethod::Single => 1,
        _ => ((scope as f64 * config.rate).round() as usize)
            .max(1)
            .min(config.max_changes),
    };
    let positions = selected.iter().flat_map(|t| t.range());
    let indices = if config.method == MutationMethod::Block {
        let len = requested.min(scope);
        let start = selected[0].start + rng.below(scope - len + 1);
        (start..start + len).collect()
    } else if config.method == MutationMethod::Sparsity {
        let eligible = positions.filter(|&index| {
            let code = parent.as_bytes()[index] as i8;
            code != 0 && code.unsigned_abs() <= config.strength
        });
        let count = eligible.clone().count();
        if count == 0 {
            return Ok(None);
        }
        sample_positions(eligible, count, requested.min(count), &mut rng)
    } else {
        sample_positions(positions, scope, requested, &mut rng)
    };

    let mut child = parent.clone();
    let codes = child.as_mut_bytes();
    let mut audit = ProjectionAudit::default();
    let changes = indices
        .into_iter()
        .map(|index| {
            let before = codes[index] as i8;
            let after = if config.method == MutationMethod::Sparsity {
                audit.requested_q8_l1 += f64::from(before.unsigned_abs());
                0
            } else {
                let magnitude = 1 + rng.below(usize::from(config.strength)) as i16;
                audit.requested_q8_l1 += f64::from(magnitude);
                let delta = if rng.below(2) == 0 {
                    -magnitude
                } else {
                    magnitude
                };
                let requested = i16::from(before) + delta;
                let next = requested.clamp(-128, 127) as i8;
                audit.clipped_sites += usize::from(i16::from(next) != requested);
                if next == before {
                    audit.reflected_sites += 1;
                    (i16::from(before) - delta).clamp(-128, 127) as i8
                } else {
                    next
                }
            };
            codes[index] = after as u8;
            Change {
                index,
                before,
                after,
            }
        })
        .collect();
    Ok(Some((child, changes, audit)))
}

// Floyd's sample without replacement uses space proportional to the requested edits.
fn sample_positions(
    mut positions: impl Iterator<Item = usize>,
    population: usize,
    count: usize,
    rng: &mut MutationRng,
) -> Vec<usize> {
    if count == population {
        return positions.collect();
    }
    let mut ranks = BTreeSet::new();
    for end in population - count..population {
        let rank = rng.below(end + 1);
        if !ranks.insert(rank) {
            ranks.insert(end);
        }
    }
    let mut first_remaining = 0;
    ranks
        .into_iter()
        .map(|rank| {
            let position = positions
                .nth(rank - first_remaining)
                .expect("sampled rank is in scope");
            first_remaining = rank + 1;
            position
        })
        .collect()
}
