use crate::babel::{ADDRESS_BYTES, BabelMind};
use crate::guided::answer_metrics::{Answer, Observation, ProbeKind, Sensitivity};
use crate::guided::frozen_core::{Bank, Benchmark, correct_rate};
use crate::{EMBEDDING_DIM, VOCAB_SIZE};
use serde::{Deserialize, Serialize};

pub const VERSION: &str = "behavior-profile-v1";

fn greedy_entropy(frequencies: &[u32; VOCAB_SIZE], n: usize) -> f64 {
    frequencies
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| {
            let p = f64::from(count) / n as f64;
            -p * libm::log(p)
        })
        .sum()
}

fn normalized_entropy(entropy: f64, n: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    (entropy / libm::log(n.min(VOCAB_SIZE) as f64)).clamp(0.0, 1.0)
}

pub fn greedy_output_diversity(outputs: &[u8]) -> f64 {
    let mut frequencies = [0; VOCAB_SIZE];
    for &byte in outputs {
        frequencies[usize::from(byte)] += 1;
    }
    normalized_entropy(greedy_entropy(&frequencies, outputs.len()), outputs.len())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    ConstantOutput,
    DominantByte,
    LowAnswerMass,
    HighAnswerMass,
    InputInsensitive,
    InputSensitive,
    PositionDependent,
    CorrectQueryReaction,
    TaskSpecialized,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub output_diversity: f64,
    pub greedy_entropy: f64,
    pub output_entropy: f64,
    pub answer_mass: f64,
    pub conditional_accuracy: f64,
    pub conditional_target_probability: f64,
    pub input_sensitivity: f64,
    pub correct_reaction_rate: f64,
    pub dominant_byte: u8,
    pub dominant_output_rate: f64,
    pub raw_exact: f64,
    pub pair_exact: Option<f64>,
    pub mean_target_log_probability: f64,
    pub weight_sparsity: f64,
    pub probes: Vec<Sensitivity>,
    pub outputs: Vec<u8>,
    pub labels: Vec<Label>,
}

impl Profile {
    pub fn evaluate(bank: &Bank, mind: &BabelMind) -> Self {
        Self::with_readout(bank, mind, None)
    }

    pub(super) fn with_readout(
        bank: &Bank,
        mind: &BabelMind,
        cache: Option<&[[f32; EMBEDDING_DIM]]>,
    ) -> Self {
        let observations = bank.observe_rows(mind, cache);
        let zeros = mind
            .address()
            .as_bytes()
            .iter()
            .filter(|&&b| b == 0)
            .count();
        Self::summarize(bank, &observations, zeros)
    }

    fn summarize(bank: &Bank, rows: &[Observation], zeros: usize) -> Self {
        let n = rows.len() as f64;
        let mean =
            |project: fn(&Answer) -> f64| rows.iter().map(|r| project(&r.answer)).sum::<f64>() / n;
        let outputs: Vec<_> = rows.iter().map(|row| row.answer.raw).collect();
        let mut frequencies = [0; VOCAB_SIZE];
        for &byte in &outputs {
            frequencies[usize::from(byte)] += 1;
        }
        let (dominant_byte, dominant_count) = frequencies
            .iter()
            .copied()
            .enumerate()
            .max_by_key(|&(byte, count)| (count, std::cmp::Reverse(byte)))
            .unwrap();
        let greedy_entropy = greedy_entropy(&frequencies, rows.len());
        let output_diversity = normalized_entropy(greedy_entropy, rows.len());
        let probes = bank.probe_results(rows);
        let correct_reaction_rate =
            probes.iter().map(correct_rate).sum::<f64>() / probes.len() as f64;
        let input_sensitivity =
            probes.iter().map(|p| p.mean_total_variation).sum::<f64>() / probes.len() as f64;
        let pair_exact = probes
            .iter()
            .find(|p| p.kind == ProbeKind::Query)
            .map(correct_rate);
        let mut profile = Self {
            output_diversity,
            greedy_entropy,
            output_entropy: mean(|r| r.entropy),
            answer_mass: mean(Answer::answer_mass),
            conditional_accuracy: mean(|r| f64::from(r.restricted == r.target)),
            conditional_target_probability: mean(Answer::conditional_target_probability),
            input_sensitivity,
            correct_reaction_rate,
            dominant_byte: dominant_byte as u8,
            dominant_output_rate: f64::from(dominant_count) / n,
            raw_exact: mean(|r| f64::from(r.raw == r.target)),
            pair_exact,
            mean_target_log_probability: mean(|r| r.target_log_probability),
            weight_sparsity: zeros as f64 / ADDRESS_BYTES as f64,
            probes,
            outputs,
            labels: Vec::new(),
        };
        profile.labels = profile.classify(bank);
        profile
    }

    pub fn primary(&self) -> f64 {
        self.pair_exact.unwrap_or(self.raw_exact)
    }

    fn classify(&self, bank: &Bank) -> Vec<Label> {
        use Label::*;
        let position_agreement = bank.suite.benchmark == Benchmark::Retrieval
            && [7, 9].into_iter().any(|offset| {
                let matches = bank
                    .tasks
                    .iter()
                    .zip(&self.outputs)
                    .filter(|(task, byte)| task.prompt.as_bytes()[offset] == **byte)
                    .count();
                matches as f64 / bank.tasks.len() as f64 >= 0.90
            });
        [
            (self.dominant_output_rate == 1.0, ConstantOutput),
            (self.dominant_output_rate >= 0.80, DominantByte),
            (self.answer_mass <= 0.05, LowAnswerMass),
            (self.answer_mass >= 0.50, HighAnswerMass),
            (self.input_sensitivity <= 0.01, InputInsensitive),
            (self.input_sensitivity >= 0.10, InputSensitive),
            (position_agreement, PositionDependent),
            (
                self.pair_exact.is_some_and(|rate| rate >= 0.50),
                CorrectQueryReaction,
            ),
            (self.primary() >= 0.75, TaskSpecialized),
        ]
        .into_iter()
        .filter_map(|(matches, label)| matches.then_some(label))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark::Split;
    use crate::guided::{
        answer_metrics,
        frozen_core::{Condition, Suite},
    };

    #[test]
    fn known_populations_distinguish_greedy_entropy_from_softmax_entropy() {
        let bank = Suite {
            benchmark: Benchmark::Character,
            split: Split::Discovery,
            condition: Condition::Base,
            seed: 1,
            rounds: 2,
        }
        .behavior_bank()
        .unwrap();
        let make = |output: &dyn Fn(usize, u8) -> Option<u8>| {
            let rows: Vec<_> = bank
                .tasks
                .iter()
                .enumerate()
                .map(|(i, task)| {
                    let target = task.target.as_bytes()[0];
                    let mut logits = [0.0; VOCAB_SIZE];
                    if let Some(byte) = output(i, target) {
                        logits[byte as usize] = 50.0;
                    }
                    answer_metrics::observe(&logits, b"ABCD", target)
                })
                .collect();
            Profile::summarize(&bank, &rows, ADDRESS_BYTES)
        };
        let constant = make(&|_, _| None);
        assert_eq!(constant.output_diversity, 0.0);
        assert_eq!(constant.output_entropy, libm::log(256.0));
        assert_eq!(constant.weight_sparsity, 1.0);
        assert_eq!(constant.correct_reaction_rate, 0.0);
        assert_eq!(constant.input_sensitivity, 0.0);
        assert!(constant.labels.contains(&Label::ConstantOutput));
        assert!(constant.labels.contains(&Label::InputInsensitive));
        let correct = make(&|_, target| Some(target));
        assert_eq!(correct.raw_exact, 1.0);
        assert_eq!(correct.correct_reaction_rate, 1.0);
        assert!((correct.output_diversity - 2.0 / 3.0).abs() < 1e-14);
        assert!(correct.output_entropy < 1e-12);
        let varied_wrong = make(&|i, _| Some(i as u8));
        assert_eq!(varied_wrong.output_diversity, 1.0);
        assert_eq!(varied_wrong.raw_exact, 0.0);
        assert_eq!(varied_wrong.correct_reaction_rate, 0.0);
    }
}
