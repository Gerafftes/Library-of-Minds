//! Exact public and confirmation scoring for the budget-matched final comparison.

use super::{Profile, Quality, cell_index, experiment::historical_suite};
use crate::babel::{BabelAddress, BabelMind};
use crate::benchmark::retrieval::{self, Evaluation, fitness, preflight};
use crate::guided::frozen_core::{Bank, Benchmark};
use crate::guided::parameter_mask::{Mask, Scope};
use crate::inference::prefix::{Head, Plan, Scratch};
use crate::tokenizer::greedy;
use crate::{EMBEDDING_DIM, PARAMETER_COUNT, Weights};
use serde::Serialize;

pub use crate::inference::prefix::Work;

pub const DISCOVERY_CALLS: usize = 144;
pub const VALIDATION_CALLS: usize = 3072;

pub struct DiscoveryBanks {
    historical: Bank,
    modern: retrieval::Bank,
    historical_plan: Plan,
    modern_plan: Plan,
    pub prompt_bytes: usize,
}

impl DiscoveryBanks {
    pub fn new(task: Benchmark) -> Result<Self, String> {
        let historical = historical_suite(task).behavior_bank()?;
        let modern = retrieval::Bank::discovery(task, preflight::DISCOVERY_SEED);
        assert_eq!(
            historical.tasks.len() + modern.rows().count(),
            DISCOVERY_CALLS
        );
        let original = || historical.tasks.iter().map(|t| t.prompt.as_str());
        let corrected = || modern.rows().map(|r| r.prompt.as_str());
        let historical_plan = Plan::new(original());
        let modern_plan = Plan::new(corrected());
        let prompt_bytes = original().chain(corrected()).map(str::len).sum();
        Ok(Self {
            historical,
            modern,
            historical_plan,
            modern_plan,
            prompt_bytes,
        })
    }

    pub fn fresh_work(&self) -> Work {
        let mut work = self.historical_plan.work();
        work += self.modern_plan.work();
        work
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Legacy {
    pub quality: Quality,
    pub cell: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Score {
    pub legacy: Legacy,
    pub combined: f64,
    pub primary: f64,
    pub raw_exact: f64,
}

struct Frozen {
    mask: Mask,
    anchor: BabelAddress,
    historical: Box<[[f32; EMBEDDING_DIM]]>,
    modern: Box<[[f32; EMBEDDING_DIM]]>,
}

pub struct Discovery<'a> {
    banks: &'a DiscoveryBanks,
    native: Weights,
    model: BabelMind,
    scratch: Scratch,
    head: Head,
    cache: Option<Frozen>,
    pub setup: Work,
}

impl<'a> Discovery<'a> {
    pub fn new(banks: &'a DiscoveryBanks, root: &BabelAddress, scope: Scope) -> Self {
        let mut scratch = Scratch::new();
        let native = root.decode();
        let cache = (scope == Scope::OutputOnly).then(|| Frozen {
            mask: Mask::new(scope),
            anchor: root.clone(),
            historical: scratch.run(&banks.historical_plan, &native).into(),
            modern: scratch.run(&banks.modern_plan, &native).into(),
        });
        let mut setup = Work::default();
        if cache.is_some() {
            setup += banks.historical_plan.work();
            setup += banks.modern_plan.work();
        }
        Self {
            banks,
            native,
            model: BabelMind::new(root.clone()),
            scratch,
            head: Head::default(),
            cache,
            setup,
        }
    }

    pub fn score(
        &mut self,
        address: &BabelAddress,
        vector: Option<&[f32]>,
        legacy: Option<Legacy>,
    ) -> Result<(Score, Work), String> {
        if self
            .cache
            .as_ref()
            .is_some_and(|cache| !cache.mask.same_frozen(&cache.anchor, address))
        {
            return Err("The Output-only discovery trunk differs from its fixed anchor.".into());
        }
        let mut work = Work::default();
        if legacy.is_none() || vector.is_none() {
            self.model.replace_address(address.clone());
        }
        let legacy = match legacy {
            Some(score) => score,
            None => {
                let inputs = if let Some(cache) = &self.cache {
                    &*cache.historical
                } else {
                    work += self.banks.historical_plan.work();
                    self.scratch
                        .run(&self.banks.historical_plan, &self.model.weights)
                };
                let profile =
                    Profile::with_readout(&self.banks.historical, &self.model, Some(inputs));
                work.head_readouts += inputs.len();
                Legacy {
                    quality: Quality::from_profile(&profile),
                    cell: cell_index(profile.output_diversity, profile.correct_reaction_rate)?,
                }
            }
        };
        let weights = if let Some(mut tail) = vector {
            if tail.len() != PARAMETER_COUNT {
                return Err("Expected one full FP32 parameter vector.".into());
            }
            if self.cache.is_some()
                && self.native.0[..self.native.0.len() - 2]
                    .iter()
                    .flatten()
                    .copied()
                    .ne(tail[..PARAMETER_COUNT - 16640].iter().copied())
            {
                return Err("The FP32 vector changed a cached trunk.".into());
            }
            for tensor in &mut self.native.0 {
                let (current, rest) = tail.split_at(tensor.len());
                tensor.copy_from_slice(current);
                tail = rest;
            }
            &self.native
        } else {
            &self.model.weights
        };
        let inputs = if let Some(cache) = &self.cache {
            &*cache.modern
        } else {
            work += self.banks.modern_plan.work();
            self.scratch.run(&self.banks.modern_plan, weights)
        };
        let mut input = inputs.iter();
        self.head.load(weights);
        let (metrics, _) = fitness::score_logits(&self.banks.modern, |_| {
            self.head.logits(weights, input.next().unwrap())
        });
        work.head_readouts += inputs.len();
        Ok((
            Score {
                legacy,
                combined: metrics.combined,
                primary: metrics.order_invariant_exact.unwrap_or(metrics.raw_exact),
                raw_exact: metrics.raw_exact,
            },
            work,
        ))
    }

    pub fn owned_bytes(&self) -> usize {
        self.scratch.owned_bytes()
            + self.head.owned_bytes()
            + 2 * PARAMETER_COUNT * size_of::<f32>()
            + PARAMETER_COUNT * (1 + usize::from(self.cache.is_some()))
            + self.cache.as_ref().map_or(0, |c| {
                (c.historical.len() + c.modern.len()) * size_of::<[f32; EMBEDDING_DIM]>()
            })
    }
}

pub fn public_bank(task: Benchmark) -> Result<retrieval::Bank, String> {
    retrieval::Bank::validation_prefix(
        task,
        preflight::VALIDATION_SEED,
        if task == Benchmark::Character {
            768
        } else {
            64
        },
    )
}

pub struct BankEvaluator<'a> {
    bank: &'a retrieval::Bank,
    plan: Plan,
    scratch: Scratch,
    head: Head,
}

#[derive(Serialize)]
pub struct Assessed {
    pub result: Evaluation,
    pub combined: Option<f64>,
    pub work: Work,
    pub prompt_bytes: usize,
    pub workspace_bytes: usize,
}

impl<'a> BankEvaluator<'a> {
    pub fn new(bank: &'a retrieval::Bank) -> Self {
        let plan = Plan::new(bank.rows().map(|row| row.prompt.as_str()));
        Self {
            bank,
            plan,
            scratch: Scratch::new(),
            head: Head::default(),
        }
    }

    pub fn evaluate(&mut self, address: &BabelAddress, combined: bool) -> Result<Assessed, String> {
        let weights = address.decode();
        let inputs = self.scratch.run(&self.plan, &weights);
        self.head.load(&weights);
        let (combined, observations) = if combined {
            let mut rows = inputs.iter();
            let (metrics, outputs) = fitness::score_logits(self.bank, |_| {
                self.head.logits(&weights, rows.next().unwrap())
            });
            (Some(metrics.combined), outputs)
        } else {
            (
                None,
                inputs
                    .iter()
                    .map(|input| greedy(&self.head.logits(&weights, input), 0..=u8::MAX))
                    .collect(),
            )
        };
        let result = self.bank.score_predictions(observations.iter().copied())?;
        let mut work = self.plan.work();
        work.head_readouts = inputs.len();
        Ok(Assessed {
            result,
            combined,
            work,
            prompt_bytes: self.bank.rows().map(|r| r.prompt.len()).sum(),
            workspace_bytes: self.scratch.owned_bytes()
                + self.head.owned_bytes()
                + size_of::<f32>() * PARAMETER_COUNT,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::behavior::Profile;

    #[test]
    fn discovery_and_public_batches_match_the_original_scorers() {
        for task in preflight::BENCHMARKS {
            let banks = DiscoveryBanks::new(task).unwrap();
            let root = BabelAddress::seeded(226, 0);
            let mut evaluator = Discovery::new(&banks, &root, Scope::OutputOnly);
            let change = Mask::new(Scope::OutputOnly).project(&root, BabelAddress::seeded(7, 0));
            let model = BabelMind::new(change.clone());
            let (fast, cost) = evaluator.score(&change, None, None).unwrap();
            let profile = Profile::evaluate(&banks.historical, &model);
            let (ordinary, _) = fitness::evaluate(&banks.modern, &model);
            assert_eq!(fast.legacy.quality, Quality::from_profile(&profile));
            assert_eq!(fast.combined.to_bits(), ordinary.combined.to_bits());
            assert_eq!(fast.raw_exact, ordinary.raw_exact);
            assert_eq!(cost.head_readouts, DISCOVERY_CALLS);
            assert_eq!(cost.transformer_token_steps, 0);
            let small =
                retrieval::Bank::validation_prefix(task, preflight::VALIDATION_SEED, 2).unwrap();
            let measured = BankEvaluator::new(&small).evaluate(&change, false).unwrap();
            let direct = small.evaluate(&model);
            assert_eq!(
                serde_json::to_value(measured.result).unwrap(),
                serde_json::to_value(direct).unwrap()
            );
        }
    }
}
