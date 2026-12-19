//! Native measurements that bridge the Phase 7.3 atlas and the Phase 7.4 objective.

use super::{Profile, Quality};
use crate::EMBEDDING_DIM;
use crate::babel::BabelMind;
use crate::benchmark::Split;
use crate::benchmark::retrieval::{self, fitness, preflight::DISCOVERY_SEED};
use crate::guided::frozen_core::{Bank, Benchmark, Condition, Suite};
use crate::guided::parameter_mask::{Mask, Scope};
use crate::inference::{DecodeContext, project_readout};
use crate::tokenizer::greedy;
use serde::Serialize;

pub const LOGITS_PER_CANDIDATE: usize = 152;

pub fn historical_suite(benchmark: Benchmark) -> Suite {
    Suite {
        benchmark,
        split: Split::Discovery,
        condition: Condition::Base,
        seed: 7311,
        rounds: if benchmark == Benchmark::Character {
            12
        } else {
            2
        },
    }
}

#[derive(Serialize)]
pub struct PositionProbe {
    original_row: usize,
    prompt: String,
    target: u8,
}

pub struct Banks {
    historical: Bank,
    corrected: retrieval::Bank,
    position: Vec<PositionProbe>,
}

impl Banks {
    pub fn new(benchmark: Benchmark) -> Result<Self, String> {
        let historical = historical_suite(benchmark).behavior_bank()?;
        let corrected = retrieval::Bank::discovery(benchmark, DISCOVERY_SEED);
        let mut position = Vec::new();
        for target in b'A'..=b'D' {
            for n in 0..2 {
                let mut matching = corrected.rows().enumerate().filter(|(index, row)| {
                    row.target == target
                        && (benchmark == Benchmark::Character || (index % 4) / 2 == n)
                });
                let (index, row) = matching
                    .nth(if benchmark == Benchmark::Character {
                        n
                    } else {
                        0
                    })
                    .ok_or("Position bank lacks a matched discovery row.")?;
                let (head, tail) = row
                    .prompt
                    .rsplit_once('|')
                    .ok_or("Missing task separator.")?;
                let body = tail.strip_suffix('=').ok_or("Missing answer marker.")?;
                let prompt = if benchmark == Benchmark::Character {
                    let (codebook, tag) = head
                        .split_once(";e")
                        .ok_or("Invalid Character Selection row.")?;
                    format!("{codebook};e{body}|{tag}=")
                } else {
                    let (records, key) = body.split_once('?').ok_or("Invalid Retrieval row.")?;
                    format!("{head}|{key}?{records}=")
                };
                assert_eq!(prompt.len(), row.prompt.len());
                position.push(PositionProbe {
                    original_row: index,
                    prompt,
                    target,
                });
            }
        }
        assert_eq!(
            historical.tasks.len() + corrected.rows().count() + position.len(),
            LOGITS_PER_CANDIDATE
        );
        Ok(Self {
            historical,
            corrected,
            position,
        })
    }

    pub fn prompt_bytes(&self) -> usize {
        self.historical
            .tasks
            .iter()
            .map(|r| r.prompt.len())
            .chain(self.corrected.rows().map(|r| r.prompt.len()))
            .chain(self.position.iter().map(|r| r.prompt.len()))
            .sum()
    }

    pub fn position_probes(&self) -> &[PositionProbe] {
        &self.position
    }
}

#[derive(Serialize)]
pub struct Observation {
    pub legacy: Quality,
    pub diversity: f64,
    pub reaction: f64,
    pub input_sensitivity: f64,
    pub answer_mass: f64,
    pub conditional_accuracy: f64,
    pub position_sensitivity: f64,
    pub legacy_bytes: Vec<u8>,
    pub corrected: fitness::FitnessScores,
}

struct CachedTrunk {
    historical: Vec<[f32; EMBEDDING_DIM]>,
    corrected_and_position: Vec<[f32; EMBEDDING_DIM]>,
    mask: Mask,
}

pub struct Evaluator<'a> {
    banks: &'a Banks,
    anchor: &'a BabelMind,
    cached: Option<CachedTrunk>,
    context: DecodeContext,
}

impl<'a> Evaluator<'a> {
    pub fn new(banks: &'a Banks, anchor: &'a BabelMind, scope: Scope) -> Self {
        let mut context = DecodeContext::new();
        let cached = (scope == Scope::OutputOnly).then(|| {
            let corrected_and_position = banks
                .corrected
                .rows()
                .map(|r| r.prompt.as_str())
                .chain(banks.position.iter().map(|r| r.prompt.as_str()))
                .map(|prompt| {
                    context.start(prompt);
                    context.readout_input(&anchor.weights)
                })
                .collect();
            CachedTrunk {
                historical: banks.historical.readout_inputs(anchor),
                corrected_and_position,
                mask: Mask::new(scope),
            }
        });
        Self {
            banks,
            anchor,
            cached,
            context,
        }
    }

    pub fn observe(&mut self, model: &BabelMind) -> Result<Observation, String> {
        if self
            .cached
            .as_ref()
            .is_some_and(|c| !c.mask.same_frozen(self.anchor.address(), model.address()))
        {
            return Err("The candidate differs from the frozen Output-only trunk.".into());
        }
        let historical = Profile::with_readout(
            &self.banks.historical,
            model,
            self.cached.as_ref().map(|c| c.historical.as_slice()),
        );
        let mut i = 0;
        let context = &mut self.context;
        let mut logits = |prompt: &str| {
            let value = if let Some(cache) = &self.cached {
                project_readout(&model.weights, &cache.corrected_and_position[i])
            } else {
                context.start(prompt);
                context.logits(&model.weights)
            };
            i += 1;
            value
        };
        let (corrected, outputs) =
            fitness::score_logits(&self.banks.corrected, |row| logits(&row.prompt));
        let changed = self
            .banks
            .position
            .iter()
            .filter(|probe| {
                greedy(&logits(&probe.prompt), 0..=u8::MAX) != outputs[probe.original_row]
            })
            .count();
        Ok(Observation {
            legacy: Quality::from_profile(&historical),
            diversity: historical.output_diversity,
            reaction: historical.correct_reaction_rate,
            input_sensitivity: historical.input_sensitivity,
            answer_mass: historical.answer_mass,
            conditional_accuracy: historical.conditional_accuracy,
            position_sensitivity: changed as f64 / self.banks.position.len() as f64,
            legacy_bytes: historical.outputs,
            corrected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babel::BabelAddress;

    #[test]
    fn cached_discovery_and_position_probes_agree_in_both_benchmarks() {
        let root = BabelAddress::seeded(226, 0);
        let variant = BabelAddress::seeded(7, 0);
        let anchor = BabelMind::new(root.clone());
        let arm = BabelMind::new(Mask::new(Scope::OutputOnly).project(&root, variant.clone()));
        for task in [Benchmark::Character, Benchmark::Retrieval] {
            let banks = Banks::new(task).unwrap();
            let mut cached = Evaluator::new(&banks, &anchor, Scope::OutputOnly);
            let mut direct = Evaluator::new(&banks, &anchor, Scope::FullModel);
            assert_eq!(
                serde_json::to_value(cached.observe(&arm).unwrap()).unwrap(),
                serde_json::to_value(direct.observe(&arm).unwrap()).unwrap()
            );
            assert!(cached.observe(&BabelMind::new(variant.clone())).is_err());
        }
    }
}
