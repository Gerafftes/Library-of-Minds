//! Phase 7.2 one-byte task banks and independent assessments.

use std::collections::BTreeSet;

use crate::EMBEDDING_DIM;
use crate::babel::BabelMind;
use crate::benchmark::{Example, Family, MAX_ROUNDS, Profile, Split, Task, summarize};
use crate::inference::{DecodeContext, project_readout};
use crate::rng::splitmix_finalize;
use serde::{Deserialize, Serialize};

use super::answer_metrics::{self, Answer, Observation, ProbeKind, Sensitivity};

pub const DATASET_VERSION: &str = "frozen-core-byte-tasks-v1";
pub const ATLAS_DATASET_VERSION: &str = "behavioral-atlas-byte-tasks-v1";
pub const BANK_COUNT: u32 = 7;
const KNOWN: &[u8; 4] = b"ABCD";
const NEW: &[u8; 4] = b"WXYZ";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Benchmark {
    Character,
    Retrieval,
}

impl Benchmark {
    fn family(self) -> Family {
        match self {
            Self::Character => Family::Character,
            Self::Retrieval => Family::Copy,
        }
    }

    pub fn prompts_per_round(self) -> u32 {
        match self {
            Self::Character => 4,
            Self::Retrieval => 24,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Condition {
    #[default]
    Base,
    Delimiters,
    Position,
    InputSymbols,
    TargetCoding,
    BothSymbols,
}

impl Condition {
    pub const HELD_OUT: [Self; 6] = [
        Self::Base,
        Self::Delimiters,
        Self::Position,
        Self::InputSymbols,
        Self::TargetCoding,
        Self::BothSymbols,
    ];

    fn probe(self) -> Option<ProbeKind> {
        match self {
            Self::Base => None,
            Self::Delimiters => Some(ProbeKind::Delimiters),
            Self::Position => Some(ProbeKind::RecordOrder),
            Self::InputSymbols | Self::TargetCoding | Self::BothSymbols => Some(ProbeKind::Symbols),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Suite {
    pub benchmark: Benchmark,
    pub split: Split,
    pub condition: Condition,
    pub seed: u32,
    pub rounds: u32,
}

pub struct Bank {
    pub suite: Suite,
    pub tasks: Vec<Task>,
    alphabet: &'static [u8; 4],
    probes: Vec<(ProbeKind, Vec<(usize, usize)>)>,
    version: &'static str,
}

impl Suite {
    pub fn bank(self) -> Result<Bank, String> {
        self.build_bank(false)
    }

    pub fn behavior_bank(self) -> Result<Bank, String> {
        self.build_bank(true)
    }

    fn build_bank(self, atlas: bool) -> Result<Bank, String> {
        if !(2..=MAX_ROUNDS).contains(&self.rounds)
            || (self.split != Split::HeldOut && self.condition != Condition::Base)
        {
            return Err(format!(
                "Use 2 to {MAX_ROUNDS} tags. Format changes belong in held-out tests."
            ));
        }
        let new_symbols = if atlas { b"EFGH" } else { NEW };
        let incoming = match self.condition {
            Condition::InputSymbols | Condition::BothSymbols => new_symbols,
            _ => KNOWN,
        };
        let alphabet = match self.condition {
            Condition::TargetCoding | Condition::BothSymbols => new_symbols,
            _ => KNOWN,
        };
        let (left, right) = match (self.condition, atlas) {
            (Condition::Delimiters, true) => ('{', '}'),
            (Condition::Delimiters, false) => ('[', ']'),
            _ => ('|', '='),
        };
        let partition = match self.split {
            Split::Discovery => 0,
            Split::Validation => 1,
            Split::HeldOut => 2,
        };
        let prefix = char::from(if atlas { b"89a" } else { b"567" }[partition]);
        let mut draws = 0;
        let mut seen = BTreeSet::new();
        let mut tasks = Vec::new();
        for round in 0..self.rounds {
            let instance = loop {
                let tag = splitmix_finalize(u64::from(self.seed) << 32 | draws) & 0x0fff;
                draws += 1;
                if seen.insert(tag) {
                    break tag;
                }
            };
            let tag = format!("{prefix}{instance:03x}");
            let mut add = |prompt, target| {
                tasks.push(Task {
                    family: self.benchmark.family(),
                    split: self.split,
                    seed: self.seed,
                    round,
                    prompt,
                    target: String::from(char::from(target)),
                });
            };
            match self.benchmark {
                Benchmark::Character => {
                    for (&value, &target) in incoming.iter().zip(alphabet) {
                        let value = char::from(value);
                        let prompt = if self.condition == Condition::Position {
                            format!("e{value}{}{left}{prefix}{right}", &tag[1..])
                        } else {
                            format!("e{tag}{left}{value}{right}")
                        };
                        add(prompt, target);
                    }
                }
                Benchmark::Retrieval => {
                    for (a, &first) in incoming.iter().enumerate() {
                        for (b, &second) in incoming.iter().enumerate() {
                            if a == b {
                                continue;
                            }
                            let (first, second) = (char::from(first), char::from(second));
                            let records = if self.condition == Condition::Position {
                                format!("b{second}a{first}")
                            } else {
                                format!("a{first}b{second}")
                            };
                            for (query, target) in [('a', alphabet[a]), ('b', alphabet[b])] {
                                add(format!("r{tag}{left}{records}?{query}{right}"), target);
                            }
                        }
                    }
                }
            }
        }
        let mut probes = local_probes(self.benchmark, self.rounds as usize);
        if atlas {
            if self.benchmark == Benchmark::Character {
                probes[1].0 = ProbeKind::IrrelevantTag;
            } else {
                let per_tag = self.benchmark.prompts_per_round() as usize;
                let pairs = (0..tasks.len() - per_tag)
                    .map(|i| (i, i + per_tag))
                    .collect();
                probes.push((ProbeKind::IrrelevantTag, pairs));
            }
        }
        Ok(Bank {
            suite: self,
            tasks,
            alphabet,
            probes,
            version: if atlas {
                ATLAS_DATASET_VERSION
            } else {
                DATASET_VERSION
            },
        })
    }
}

fn local_probes(benchmark: Benchmark, rounds: usize) -> Vec<(ProbeKind, Vec<(usize, usize)>)> {
    let mut relevant = Vec::new();
    let mut irrelevant = Vec::new();
    let mut query = Vec::new();
    match benchmark {
        Benchmark::Character => {
            for tag in 0..rounds {
                for a in 0..4 {
                    for b in a + 1..4 {
                        relevant.push((tag * 4 + a, tag * 4 + b));
                    }
                    if tag + 1 < rounds {
                        irrelevant.push((tag * 4 + a, (tag + 1) * 4 + a));
                    }
                }
            }
        }
        Benchmark::Retrieval => {
            for tag in 0..rounds {
                let index = |a: usize, b, q| tag * 24 + 2 * (a * 3 + b - usize::from(b > a)) + q;
                for a in 0..4 {
                    for b in (0..4).filter(|&b| b != a) {
                        query.push((index(a, b, 0), index(a, b, 1)));
                        for c in (0..4).filter(|&c| c != a && c != b) {
                            relevant.push((index(a, b, 0), index(c, b, 0)));
                            relevant.push((index(a, b, 1), index(a, c, 1)));
                            irrelevant.push((index(a, b, 0), index(a, c, 0)));
                            irrelevant.push((index(a, b, 1), index(c, b, 1)));
                        }
                    }
                }
            }
        }
    }
    let mut probes = vec![
        (ProbeKind::RelevantValue, relevant),
        (ProbeKind::IrrelevantValue, irrelevant),
    ];
    if benchmark == Benchmark::Retrieval {
        probes.push((ProbeKind::Query, query));
    }
    probes
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    pub answer_mass: f64,
    pub conditional_accuracy: f64,
    pub conditional_target_probability: f64,
    pub mean_log_answer_mass: f64,
    pub mean_log_conditional_target: f64,
    pub pair_exact: Option<f64>,
    pub correct_sensitivity: f64,
    pub output_entropy: f64,
    pub dominant_output_rate: f64,
}

pub(crate) struct Evaluation {
    pub profile: Profile,
    pub metrics: Metrics,
    sensitivity: Vec<Sensitivity>,
    observations: Vec<Observation>,
}

impl Bank {
    pub(crate) fn readout_inputs(&self, mind: &BabelMind) -> Vec<[f32; EMBEDDING_DIM]> {
        let mut context = DecodeContext::new();
        self.tasks
            .iter()
            .map(|task| {
                context.start(&task.prompt);
                context.readout_input(&mind.weights)
            })
            .collect()
    }

    pub(crate) fn evaluate(
        &self,
        mind: &BabelMind,
        cache: Option<&[[f32; EMBEDDING_DIM]]>,
    ) -> Evaluation {
        self.summarize(mind.model_id(), self.observe_rows(mind, cache))
    }

    pub(crate) fn observe_rows(
        &self,
        mind: &BabelMind,
        cache: Option<&[[f32; EMBEDDING_DIM]]>,
    ) -> Vec<Observation> {
        let mut context = DecodeContext::new();
        self.tasks
            .iter()
            .enumerate()
            .map(|(i, task)| {
                let logits = if let Some(cache) = cache {
                    project_readout(&mind.weights, &cache[i])
                } else {
                    context.start(&task.prompt);
                    context.logits(&mind.weights)
                };
                answer_metrics::observe(&logits, self.alphabet, task.target.as_bytes()[0])
            })
            .collect()
    }

    pub(crate) fn probe_results(&self, observations: &[Observation]) -> Vec<Sensitivity> {
        self.probes
            .iter()
            .map(|(kind, pairs)| {
                answer_metrics::sensitivity(
                    *kind,
                    pairs
                        .iter()
                        .map(|&(i, j)| (&observations[i], &observations[j])),
                )
            })
            .collect()
    }

    fn summarize(&self, id: &str, observations: Vec<Observation>) -> Evaluation {
        let sensitivity = self.probe_results(&observations);
        let n = observations.len() as f64;
        let mean = |project: fn(&Answer) -> f64| {
            observations.iter().map(|r| project(&r.answer)).sum::<f64>() / n
        };
        let mut frequencies = [0; 256];
        let examples = self
            .tasks
            .iter()
            .zip(&observations)
            .map(|(task, row)| {
                frequencies[usize::from(row.answer.raw)] += 1;
                Example {
                    task: task.clone(),
                    generated: vec![row.answer.raw],
                    exact_match: row.answer.raw == row.answer.target,
                    mean_log_probability: row.answer.target_log_probability,
                    mean_output_entropy: row.answer.entropy,
                    shuffled_target: None,
                }
            })
            .collect();
        let mut profile = summarize(id, examples, self.tasks.len() as u32);
        profile.benchmark_version = answer_metrics::VERSION.into();
        profile.generator_version = self.version.into();
        profile.evidence = false;
        let metrics = Metrics {
            answer_mass: mean(Answer::answer_mass),
            conditional_accuracy: mean(|r| f64::from(r.restricted == r.target)),
            conditional_target_probability: mean(Answer::conditional_target_probability),
            mean_log_answer_mass: mean(|r| r.log_answer_mass),
            mean_log_conditional_target: mean(|r| r.log_conditional_target),
            pair_exact: sensitivity
                .iter()
                .find(|p| p.kind == ProbeKind::Query)
                .map(correct_rate),
            correct_sensitivity: sensitivity.iter().map(correct_rate).sum::<f64>()
                / sensitivity.len() as f64,
            output_entropy: -frequencies
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = f64::from(c) / n;
                    p * libm::log(p)
                })
                .sum::<f64>(),
            dominant_output_rate: profile.dominant_output_rate,
        };
        Evaluation {
            profile,
            metrics,
            sensitivity,
            observations,
        }
    }

    fn controls(&self) -> Controls {
        let constant = self.control(|_, _| self.alphabet[0]);
        let random = self.control(|i, _| {
            self.alphabet[(splitmix_finalize(
                0x7d09_5732_0cc1_0000 ^ (u64::from(self.suite.seed) << 16) ^ i as u64,
            ) & 3) as usize]
        });
        let position = self.control(|_, task| {
            let prompt = task.prompt.as_bytes();
            match self.suite.benchmark {
                Benchmark::Character => prompt[6],
                Benchmark::Retrieval => {
                    if prompt[11] == b'a' {
                        prompt[7]
                    } else {
                        prompt[9]
                    }
                }
            }
        });
        let first = (self.suite.benchmark == Benchmark::Retrieval)
            .then(|| self.control(|_, task| task.prompt.as_bytes()[7]));
        Controls {
            constant,
            random,
            position,
            first_value: first,
        }
    }

    fn control(&self, prediction: impl Fn(usize, &Task) -> u8) -> Control {
        let correct: Vec<_> = self
            .tasks
            .iter()
            .enumerate()
            .map(|(i, task)| prediction(i, task) == task.target.as_bytes()[0])
            .collect();
        Control {
            exact: correct.iter().filter(|&&r| r).count() as f64 / correct.len() as f64,
            pair_exact: (self.suite.benchmark == Benchmark::Retrieval).then(|| {
                let pairs = correct.chunks_exact(2);
                pairs.clone().filter(|pair| pair[0] && pair[1]).count() as f64 / pairs.len() as f64
            }),
        }
    }
}

pub(crate) fn correct_rate(probe: &Sensitivity) -> f64 {
    probe.correct as f64 / probe.pairs as f64
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Control {
    pub exact: f64,
    pub pair_exact: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Controls {
    pub constant: Control,
    pub random: Control,
    pub position: Control,
    pub first_value: Option<Control>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub suite: Suite,
    pub profile: Profile,
    pub metrics: Metrics,
    pub answers: Vec<Answer>,
    pub sensitivity: Vec<Sensitivity>,
    pub matched_base: Option<Sensitivity>,
    pub controls: Controls,
    pub primary_interval: [f64; 2],
}

impl Report {
    fn new(
        bank: &Bank,
        evaluation: Evaluation,
        comparisons: u32,
        matched_base: Option<Sensitivity>,
    ) -> Self {
        let primary = evaluation
            .metrics
            .pair_exact
            .unwrap_or(evaluation.profile.exact_rate);
        let radius = libm::sqrt(
            libm::log(2.0 * f64::from(comparisons) / 0.05) / (2.0 * f64::from(bank.suite.rounds)),
        );
        Self {
            suite: bank.suite,
            profile: evaluation.profile,
            metrics: evaluation.metrics,
            answers: evaluation
                .observations
                .into_iter()
                .map(|r| r.answer)
                .collect(),
            sensitivity: evaluation.sensitivity,
            matched_base,
            controls: bank.controls(),
            primary_interval: [(primary - radius).max(0.0), (primary + radius).min(1.0)],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Assessment {
    pub seed: u32,
    pub rounds: u32,
    pub comparisons: u32,
    pub exploratory: bool,
    pub validation: Report,
    pub held_out: Vec<Report>,
}

pub fn assess(
    mind: &BabelMind,
    benchmark: Benchmark,
    seed: u32,
    rounds: u32,
    comparisons: u32,
    exploratory: bool,
) -> Result<Assessment, String> {
    assess_banks(
        mind,
        benchmark,
        seed,
        rounds,
        comparisons,
        exploratory,
        Suite::bank,
    )
}

pub fn assess_behavior(
    mind: &BabelMind,
    benchmark: Benchmark,
    seed: u32,
    rounds: u32,
    comparisons: u32,
) -> Result<Assessment, String> {
    assess_banks(
        mind,
        benchmark,
        seed,
        rounds,
        comparisons,
        false,
        Suite::behavior_bank,
    )
}

fn assess_banks(
    mind: &BabelMind,
    benchmark: Benchmark,
    seed: u32,
    rounds: u32,
    comparisons: u32,
    exploratory: bool,
    build_bank: fn(Suite) -> Result<Bank, String>,
) -> Result<Assessment, String> {
    if comparisons < BANK_COUNT {
        return Err("Count every validation and held-out bank in the correction.".into());
    }
    let validation_suite = Suite {
        benchmark,
        split: Split::Validation,
        condition: Condition::Base,
        seed,
        rounds,
    };
    let validation = build_bank(validation_suite)?;
    let validation_report = Report::new(
        &validation,
        validation.evaluate(mind, None),
        comparisons,
        None,
    );
    let base_suite = Suite {
        split: Split::HeldOut,
        ..validation_suite
    };
    let base_bank = build_bank(base_suite)?;
    let base = base_bank.evaluate(mind, None);
    let mut shifted = Vec::new();
    for condition in Condition::HELD_OUT.into_iter().skip(1) {
        let bank = build_bank(Suite {
            condition,
            ..base_suite
        })?;
        let evaluation = bank.evaluate(mind, None);
        let probe = answer_metrics::sensitivity(
            condition.probe().unwrap(),
            base.observations.iter().zip(&evaluation.observations),
        );
        shifted.push(Report::new(&bank, evaluation, comparisons, Some(probe)));
    }
    let held_out = std::iter::once(Report::new(&base_bank, base, comparisons, None))
        .chain(shifted)
        .collect();
    Ok(Assessment {
        seed,
        rounds,
        comparisons,
        exploratory,
        validation: validation_report,
        held_out,
    })
}

pub(crate) fn validate_assessment(
    assessment: &Assessment,
    benchmark: Benchmark,
    id: &str,
) -> Result<(), String> {
    if assessment.comparisons < BANK_COUNT || assessment.held_out.len() != Condition::HELD_OUT.len()
    {
        return Err("Incomplete Phase 7.2 assessment.".into());
    }
    let reports = std::iter::once((&assessment.validation, Split::Validation, Condition::Base))
        .chain(
            assessment
                .held_out
                .iter()
                .zip(Condition::HELD_OUT)
                .map(|(r, c)| (r, Split::HeldOut, c)),
        );
    for (report, split, condition) in reports {
        let suite = Suite {
            benchmark,
            split,
            condition,
            seed: assessment.seed,
            rounds: assessment.rounds,
        };
        let bank = suite.bank()?;
        let profile = &report.profile;
        if report.suite != suite
            || profile.model_id != id
            || profile.split != Some(split)
            || profile.benchmark_version != answer_metrics::VERSION
            || profile.generator_version != DATASET_VERSION
            || profile.task_count as usize != bank.tasks.len()
            || profile.inference_calls != profile.task_count
            || profile
                .examples
                .iter()
                .map(|e| &e.task)
                .ne(bank.tasks.iter())
            || report.answers.len() != bank.tasks.len()
            || report.answers.iter().zip(&profile.examples).any(|(a, e)| {
                e.generated != [a.raw]
                    || e.task.target.as_bytes() != [a.target]
                    || e.exact_match != (a.raw == a.target)
                    || !bank.alphabet.contains(&a.restricted)
            })
            || report.matched_base.as_ref().map(|r| r.kind) != condition.probe()
        {
            return Err("Phase 7.2 assessment differs from the frozen winner or test bank.".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babel::encode_weights;
    use crate::guided::parameter_mask::{Mask, MutationSize, Scope};
    use crate::research_weights::{MutationConfig, mutate};

    #[test]
    fn readout_cache_matches_every_logit_bit_on_mutated_heads() {
        let root = encode_weights(&crate::generate_weights(226));
        let mask = Mask::new(Scope::OutputOnly);
        let mutation = mask
            .mutation(
                &MutationConfig::default(),
                MutationSize::Absolute { count: 45 },
            )
            .unwrap();
        let original = BabelMind::new(root.clone());
        for benchmark in [Benchmark::Character, Benchmark::Retrieval] {
            let bank = Suite {
                benchmark,
                split: Split::Discovery,
                condition: Condition::Base,
                seed: 7211,
                rounds: 2,
            }
            .bank()
            .unwrap();
            let inputs = bank.readout_inputs(&original);
            for seed in [7, 73, 733] {
                let (child, _) = mutate(&root, &mutation, seed).unwrap();
                let model = BabelMind::new(child);
                let mut context = DecodeContext::new();
                for (task, input) in bank.tasks.iter().zip(&inputs) {
                    context.start(&task.prompt);
                    assert_eq!(
                        context.logits(&model.weights).map(f32::to_bits),
                        project_readout(&model.weights, input).map(f32::to_bits)
                    );
                }
                assert_eq!(
                    bank.evaluate(&model, None).metrics,
                    bank.evaluate(&model, Some(&inputs)).metrics
                );
            }
        }
    }

    #[test]
    fn paired_metrics_reject_shortcuts_and_measure_correct_changes() {
        let bank = Suite {
            benchmark: Benchmark::Retrieval,
            split: Split::Discovery,
            condition: Condition::Base,
            seed: 7211,
            rounds: 2,
        }
        .bank()
        .unwrap();
        let scripted = |success| {
            bank.tasks
                .iter()
                .map(|task| {
                    let target = task.target.as_bytes()[0];
                    let predicted = if success {
                        target
                    } else {
                        task.prompt.as_bytes()[7]
                    };
                    let mut logits = [0.0; 256];
                    logits[usize::from(predicted)] = 9.0;
                    answer_metrics::observe(&logits, KNOWN, target)
                })
                .collect()
        };
        let first = bank.summarize("first", scripted(false));
        assert_eq!(first.profile.exact_rate, 0.5);
        assert_eq!(first.metrics.pair_exact, Some(0.0));
        assert_eq!(first.sensitivity[2].changed_output, 0);
        let correct = bank.summarize("correct", scripted(true));
        assert_eq!(correct.metrics.pair_exact, Some(1.0));
        assert_eq!(correct.metrics.correct_sensitivity, 1.0);
        assert_eq!(correct.sensitivity[1].mean_total_variation, 0.0);
        assert!(correct.sensitivity[2].mean_total_variation > 0.9);
    }
}
