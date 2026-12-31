//! Diagnostics for one-byte tasks. The model still predicts over all 256 bytes.

use crate::{VOCAB_SIZE, tokenizer::greedy};
use serde::{Deserialize, Serialize};

pub const VERSION: &str = "frozen-core-answer-metrics-v1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    pub raw: u8,
    pub restricted: u8,
    pub target: u8,
    pub target_log_probability: f64,
    pub log_answer_mass: f64,
    pub log_conditional_target: f64,
    pub entropy: f64,
}

impl Answer {
    pub fn answer_mass(&self) -> f64 {
        libm::exp(self.log_answer_mass)
    }

    pub fn conditional_target_probability(&self) -> f64 {
        libm::exp(self.log_conditional_target)
    }
}

pub(crate) struct Observation {
    pub answer: Answer,
    pub probabilities: [f64; VOCAB_SIZE],
}

pub fn score_logits(
    logits: &[f32; VOCAB_SIZE],
    alphabet: &[u8],
    target: u8,
) -> Result<Answer, String> {
    if !alphabet.contains(&target)
        || !alphabet.windows(2).all(|pair| pair[0] < pair[1])
        || logits.iter().any(|logit| !logit.is_finite())
    {
        return Err("Use finite logits and a sorted answer alphabet containing the target.".into());
    }
    Ok(observe(logits, alphabet, target).answer)
}

pub(crate) fn observe(logits: &[f32; VOCAB_SIZE], alphabet: &[u8], target: u8) -> Observation {
    let raw = greedy(logits, 0..=u8::MAX);
    let restricted = greedy(logits, alphabet.iter().copied());
    let max = f64::from(logits[usize::from(raw)]);
    let subset_max = f64::from(logits[usize::from(restricted)]);
    let mut probabilities = logits.map(|logit| libm::exp(f64::from(logit) - max));
    let total: f64 = probabilities.iter().sum();
    let log_total = libm::log(total);
    let subset: f64 = alphabet
        .iter()
        .map(|&byte| libm::exp(f64::from(logits[usize::from(byte)]) - subset_max))
        .sum();
    let log_subset = libm::log(subset);
    let target_value = f64::from(logits[usize::from(target)]);
    let mut moment = 0.0;
    for (p, &logit) in probabilities.iter_mut().zip(logits) {
        *p /= total;
        moment += *p * (f64::from(logit) - max);
    }
    Observation {
        answer: Answer {
            raw,
            restricted,
            target,
            target_log_probability: target_value - max - log_total,
            log_answer_mass: (subset_max - max + log_subset - log_total).min(0.0),
            log_conditional_target: (target_value - subset_max - log_subset).min(0.0),
            entropy: log_total - moment,
        },
        probabilities,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeKind {
    Query,
    RelevantValue,
    IrrelevantValue,
    IrrelevantTag,
    RecordOrder,
    Delimiters,
    Symbols,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sensitivity {
    pub kind: ProbeKind,
    pub pairs: usize,
    pub changed_output: usize,
    pub correct: usize,
    pub mean_total_variation: f64,
}

pub(crate) fn sensitivity<'a>(
    kind: ProbeKind,
    pairs: impl IntoIterator<Item = (&'a Observation, &'a Observation)>,
) -> Sensitivity {
    let mut count = 0;
    let mut changed_output = 0;
    let mut correct = 0;
    let mut distance = 0.0;
    for (left, right) in pairs {
        count += 1;
        changed_output += usize::from(left.answer.raw != right.answer.raw);
        correct += usize::from(
            left.answer.raw == left.answer.target && right.answer.raw == right.answer.target,
        );
        distance += left
            .probabilities
            .iter()
            .zip(right.probabilities)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            * 0.5;
    }
    Sensitivity {
        kind,
        pairs: count,
        changed_output,
        correct,
        mean_total_variation: distance / count.max(1) as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn answer_and_reaction_metrics_match_independent_python() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/frozen-core-answer-metrics.json"
        ))
        .unwrap();
        let close = |actual: f64, expected: &Value| {
            let expected = expected.as_f64().unwrap();
            assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
        };
        let observations: Vec<_> = fixture["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let mut logits = [row["default"].as_f64().unwrap() as f32; VOCAB_SIZE];
                for entry in row["changes"].as_array().unwrap() {
                    logits[entry[0].as_u64().unwrap() as usize] = entry[1].as_f64().unwrap() as f32;
                }
                let alphabet: Vec<u8> = serde_json::from_value(row["alphabet"].clone()).unwrap();
                let target = row["target"].as_u64().unwrap() as u8;
                let observation = observe(&logits, &alphabet, target);
                let a = score_logits(&logits, &alphabet, target).unwrap();
                assert_eq!(a, observation.answer);
                let e = &row["expected"];
                assert_eq!(u64::from(a.raw), e["raw"].as_u64().unwrap());
                assert_eq!(u64::from(a.restricted), e["restricted"].as_u64().unwrap());
                assert_eq!(
                    a.restricted == target,
                    e["conditional_accuracy"].as_bool().unwrap()
                );
                assert_eq!(a.raw == target, e["exact"].as_bool().unwrap());
                close(a.answer_mass(), &e["answer_mass"]);
                close(
                    a.conditional_target_probability(),
                    &e["conditional_target_probability"],
                );
                close(a.log_answer_mass, &e["log_answer_mass"]);
                close(a.log_conditional_target, &e["log_conditional_target"]);
                close(a.target_log_probability, &e["target_log_probability"]);
                close(a.entropy, &e["entropy"]);
                assert!(
                    (a.target_log_probability - a.log_answer_mass - a.log_conditional_target).abs()
                        < 1e-10
                );
                observation
            })
            .collect();
        for r in fixture["reactions"].as_array().unwrap() {
            let index = |i| r["indices"][i].as_u64().unwrap() as usize;
            let s = sensitivity(
                ProbeKind::Query,
                [(&observations[index(0)], &observations[index(1)])],
            );
            assert_eq!(s.pairs, 1);
            assert_eq!(s.changed_output == 1, r["raw_change"].as_bool().unwrap());
            assert_eq!(s.correct == 1, r["correct"].as_bool().unwrap());
            close(s.mean_total_variation, &r["tv"]);
        }
    }
}
