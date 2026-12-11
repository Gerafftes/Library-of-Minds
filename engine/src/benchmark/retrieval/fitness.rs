//! Versioned discovery objectives for the order-balanced byte tasks.

use super::{Bank, Metrics, Row};
use crate::babel::{BabelAddress, BabelMind};
use crate::guided::answer_metrics;
use crate::guided::parameter_mask::{Mask, Scope};
use crate::inference::{DecodeContext, project_readout};
use crate::{EMBEDDING_DIM, VOCAB_SIZE};
use serde::Serialize;

pub const VERSION: &str = "order-balanced-fitness-v1";

#[derive(Debug, Serialize)]
pub struct FitnessScores {
    pub target_log_probability: f64,
    pub answer_mass: f64,
    pub conditional_target_probability: f64,
    pub raw_exact: f64,
    pub pair_exact: Option<f64>,
    pub order_invariant_exact: Option<f64>,
    pub correct_reaction_rate: f64,
    pub combined: f64,
}

pub fn evaluate(bank: &Bank, mind: &BabelMind) -> (FitnessScores, Vec<u8>) {
    let mut context = DecodeContext::new();
    score_logits(bank, |row| {
        context.start(&row.prompt);
        context.logits(&mind.weights)
    })
}

/// Reuse the exact trunk computation on a fixed bank while changing the byte head.
pub struct OutputOnlyEvaluator<'a> {
    bank: &'a Bank,
    anchor: BabelAddress,
    mask: Mask,
    inputs: Vec<[f32; EMBEDDING_DIM]>,
}

impl<'a> OutputOnlyEvaluator<'a> {
    pub fn new(bank: &'a Bank, mind: &BabelMind) -> Self {
        let mut context = DecodeContext::new();
        let inputs = bank
            .rows()
            .map(|row| {
                context.start(&row.prompt);
                context.readout_input(&mind.weights)
            })
            .collect();
        Self {
            bank,
            anchor: mind.address().clone(),
            mask: Mask::new(Scope::OutputOnly),
            inputs,
        }
    }

    pub fn evaluate(&self, mind: &BabelMind) -> Result<(FitnessScores, Vec<u8>), String> {
        if !self.mask.same_frozen(&self.anchor, mind.address()) {
            return Err("Output-only fitness requires the original cached trunk.".into());
        }
        let mut inputs = self.inputs.iter();
        Ok(score_logits(self.bank, |_| {
            project_readout(
                &mind.weights,
                inputs.next().expect("one readout per bank row"),
            )
        }))
    }
}

pub fn score_logits(
    bank: &Bank,
    mut logits: impl FnMut(&Row) -> [f32; VOCAB_SIZE],
) -> (FitnessScores, Vec<u8>) {
    let alphabet = bank.condition().alphabet();
    let mut logp = 0.0;
    let mut p = 0.0;
    let mut mass = 0.0;
    let mut conditional = 0.0;
    let predictions: Vec<_> = bank
        .rows()
        .map(|row| {
            let answer = answer_metrics::observe(&logits(row), alphabet, row.target).answer;
            logp += answer.target_log_probability;
            p += libm::exp(answer.target_log_probability);
            mass += answer.answer_mass();
            conditional += answer.conditional_target_probability();
            answer.raw
        })
        .collect();
    let n = predictions.len() as f64;
    let Metrics {
        raw_exact,
        pair_exact,
        order_invariant_exact,
        query_reaction,
        relevant_value,
        irrelevant_value,
    } = bank
        .score_predictions(predictions.iter().copied())
        .expect("one prediction per bank row")
        .metrics;
    let correct_reaction_rate = match (query_reaction, irrelevant_value) {
        (Some(query), Some(irrelevant)) => {
            (query.value() + relevant_value.value() + irrelevant.value()) / 3.0
        }
        _ => relevant_value.value(),
    };
    let raw_exact = raw_exact.value();
    let order_invariant_exact = order_invariant_exact.map(|rate| rate.value());
    let primary = order_invariant_exact.unwrap_or(raw_exact);
    (
        FitnessScores {
            target_log_probability: logp / n,
            answer_mass: mass / n,
            conditional_target_probability: conditional / n,
            raw_exact,
            pair_exact: pair_exact.map(|rate| rate.value()),
            order_invariant_exact,
            correct_reaction_rate,
            combined: 0.50 * (p / n) + 0.30 * primary + 0.20 * correct_reaction_rate,
        },
        predictions,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guided::frozen_core::Benchmark;

    #[test]
    fn uniform_and_favored_answer_scores_follow_the_frozen_formula() {
        let bank = Bank::discovery(Benchmark::Retrieval, 74101);
        let (uniform, _) = score_logits(&bank, |_| [0.0; VOCAB_SIZE]);
        let close = |value: f64, expected: f64| assert!((value - expected).abs() < 1e-10);
        close(uniform.target_log_probability, -libm::log(256.0));
        close(uniform.answer_mass, 1.0 / 64.0);
        close(uniform.conditional_target_probability, 0.25);
        assert_eq!(uniform.order_invariant_exact, Some(0.0));
        close(uniform.combined, 0.50 / 256.0);

        let (oracle, _) = score_logits(&bank, |row| {
            let mut logits = [0.0; VOCAB_SIZE];
            logits[usize::from(row.target)] = 2.0;
            logits
        });
        let target = libm::exp(2.0) / (libm::exp(2.0) + 255.0);
        assert_eq!(oracle.order_invariant_exact, Some(1.0));
        assert_eq!(oracle.correct_reaction_rate, 1.0);
        close(oracle.combined, 0.50 * target + 0.50);
    }

    #[test]
    fn cached_readout_matches_uncached_fitness_and_checks_the_trunk() {
        let bank = Bank::discovery(Benchmark::Character, 74101);
        let root = BabelAddress::seeded(226, 0);
        let other = BabelAddress::seeded(7, 0);
        let head = Mask::new(Scope::OutputOnly).project(&root, other.clone());
        let cache = OutputOnlyEvaluator::new(&bank, &BabelMind::new(root));
        let model = BabelMind::new(head);
        assert_eq!(
            serde_json::to_value(cache.evaluate(&model).unwrap()).unwrap(),
            serde_json::to_value(evaluate(&bank, &model)).unwrap(),
        );
        assert!(cache.evaluate(&BabelMind::new(other)).is_err());
    }
}
