//! Versioned byte tasks, raw autoregressive answers, and independent-split controls.

pub mod retrieval;
mod tasks;
pub mod v2;
pub use tasks::{Family, GENERATOR_VERSION, MAX_ROUNDS, Split, Task, tasks};

use std::collections::{BTreeMap, BTreeSet};

use crate::VOCAB_SIZE;
use crate::Weights;
use crate::babel::BabelMind;
use crate::inference::DecodeContext;
use crate::rng::splitmix_finalize;
use crate::search::log_probability;
use crate::tokenizer::greedy;
use serde::{Deserialize, Serialize};

pub const BENCHMARK_VERSION: &str = "byte-capability-profile-v1";
const MIN_EVIDENCE_ROUNDS: usize = 16;
const FAMILY_ALPHA: f64 = 0.01 / Family::ALL.len() as f64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Example {
    #[serde(flatten)]
    pub task: Task,
    pub generated: Vec<u8>,
    pub exact_match: bool,
    pub mean_log_probability: f64,
    pub mean_output_entropy: f64,
    pub shuffled_target: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FamilyRate {
    pub family: Family,
    pub split: Split,
    pub task_count: u32,
    pub exact_rate: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Profile {
    pub benchmark_version: String,
    pub generator_version: String,
    pub model_id: String,
    pub family: Option<Family>,
    pub split: Option<Split>,
    pub task_count: u32,
    pub target_bytes: u32,
    pub inference_calls: u32,
    pub exact_rate: f64,
    pub mean_log_probability: f64,
    pub byte_match_rate: f64,
    pub repetition_rate: f64,
    pub dominant_output_rate: f64,
    pub mean_output_entropy: f64,
    pub constant_exact_rate: f64,
    pub random_exact_rate: f64,
    pub uniform_byte_exact_rate: f64,
    pub shuffled_exact_rate: f64,
    pub shuffled_task_count: u32,
    pub paired_rounds: u32,
    pub paired_p_value: f64,
    pub baseline_p_value: f64,
    pub evidence: bool,
    pub per_family: Vec<FamilyRate>,
    pub examples: Vec<Example>,
}

/// Exact number of next-byte logit evaluations, independent of model output.
pub fn inference_budget(tasks: &[Task]) -> u32 {
    tasks
        .iter()
        .map(|task| match task.output_budget() {
            1 => 1,
            n => 2 * n as u32,
        })
        .sum()
}

/// Shannon entropy in nats for one raw greedy context.
fn entropy(logits: &[f32; VOCAB_SIZE]) -> f64 {
    let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mut partition = 0.0;
    let mut moment = 0.0;
    for &logit in logits {
        let value = f64::from(logit) - max;
        let weight = libm::exp(value);
        partition += weight;
        moment += weight * value;
    }
    libm::log(partition) - moment / partition
}

pub fn evaluate(mind: &BabelMind, tasks: &[Task]) -> Profile {
    evaluate_weights(&mind.weights, mind.model_id(), tasks)
}

fn evaluate_weights(weights: &Weights, model_id: &str, tasks: &[Task]) -> Profile {
    let mut raw = DecodeContext::new();
    let mut teacher = None;
    let mut inference_calls = 0;
    let examples = tasks
        .iter()
        .map(|task| {
            raw.start(&task.prompt);
            let budget = task.output_budget();
            let mut generated = Vec::with_capacity(budget);
            let mut log_sum = 0.0;
            let mut entropy_sum = 0.0;
            for &target_byte in task.target.as_bytes() {
                let logits = raw.logits(weights);
                inference_calls += 1;
                if budget == 1 {
                    log_sum = log_probability(&logits, target_byte);
                }
                entropy_sum += entropy(&logits);
                let byte = greedy(&logits, 0..=u8::MAX);
                generated.push(byte);
                raw.push(byte);
            }
            if budget > 1 {
                let teacher = teacher.get_or_insert_with(DecodeContext::new);
                teacher.start(&task.prompt);
                for &byte in task.target.as_bytes() {
                    log_sum += log_probability(&teacher.logits(weights), byte);
                    inference_calls += 1;
                    teacher.push(byte);
                }
            }
            Example {
                task: task.clone(),
                exact_match: budget > 0 && generated == task.target.as_bytes(),
                generated,
                mean_log_probability: log_sum / budget.max(1) as f64,
                mean_output_entropy: entropy_sum / budget.max(1) as f64,
                shuffled_target: None,
            }
        })
        .collect();
    summarize(model_id, examples, inference_calls)
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator.max(1) as f64
}

type Round = (Family, Split, u32, u32);

/// Pair a permuted list of target classes across its midpoint. Equal classes
/// stay together. The pairs are symmetric, disjoint, and chosen before seeing responses.
fn shuffled_pairs(
    examples: &mut [Example],
    key: Round,
    indices: &[usize],
) -> Option<(usize, usize)> {
    if indices.len() < 2 || !indices.len().is_multiple_of(2) {
        return None;
    }
    let salt = 0x94d0_49bb_1331_11eb
        ^ ((key.0 as u64) << 60)
        ^ ((key.1 as u64) << 56)
        ^ (u64::from(key.2) << 16)
        ^ u64::from(key.3);
    let mut order = indices.to_vec();
    order.sort_by_cached_key(|&i| {
        let task = &examples[i].task;
        let key = task
            .target
            .bytes()
            .fold(salt, |hash, byte| splitmix_finalize(hash ^ u64::from(byte)));
        (key, &task.target, &task.prompt)
    });
    let (a, b) = order.split_at(order.len() / 2);
    if a.iter()
        .zip(b)
        .any(|(&i, &j)| examples[i].task.target == examples[j].task.target)
    {
        return None;
    }
    let mut matched = 0;
    let mut shuffled = 0;
    for (&i, &j) in a.iter().zip(b) {
        matched += usize::from(examples[i].exact_match) + usize::from(examples[j].exact_match);
        shuffled += usize::from(examples[i].generated == examples[j].task.target.as_bytes())
            + usize::from(examples[j].generated == examples[i].task.target.as_bytes());
        examples[i].shuffled_target = Some(examples[j].task.target.clone());
        examples[j].shuffled_target = Some(examples[i].task.target.clone());
    }
    Some((matched, shuffled))
}

/// Exact one-sided sign test over non-tied rounds (at most MAX_ROUNDS in a valid suite).
fn sign_p(wins: usize, losses: usize) -> f64 {
    let trials = wins + losses;
    if wins == 0 || trials > MAX_ROUNDS as usize {
        return 1.0;
    }
    let mut term = libm::pow(0.5, trials as f64);
    let mut sum = term;
    for k in 0..losses {
        term *= (trials - k) as f64 / (k + 1) as f64;
        sum += term;
    }
    sum.min(1.0)
}

// Prevent partial, duplicated, mixed, or caller-labelled tasks from earning evidence.
fn is_complete_suite(examples: &[Example]) -> bool {
    let Some(first) = examples.first().map(|row| &row.task) else {
        return false;
    };
    let Some(rounds) = examples
        .iter()
        .map(|row| row.task.round)
        .max()
        .unwrap()
        .checked_add(1)
    else {
        return false;
    };
    let Ok(mut expected) = tasks(first.family, first.split, first.seed, rounds) else {
        return false;
    };
    let mut provided: Vec<_> = examples.iter().map(|row| &row.task).collect();
    provided.sort_unstable();
    expected.sort_unstable();
    expected.iter().eq(provided)
}

pub(crate) fn summarize(
    model_id: &str,
    mut examples: Vec<Example>,
    inference_calls: u32,
) -> Profile {
    let n = examples.len();
    let mut rounds: BTreeMap<Round, Vec<usize>> = BTreeMap::new();
    let mut families = BTreeMap::<(Family, Split), (usize, BTreeMap<&str, usize>)>::new();
    let mut outputs = BTreeMap::new();
    let mut exact = 0;
    let mut target_bytes = 0;
    let mut matching_bytes = 0;
    let mut adjacent = 0;
    let mut repeated = 0;
    let mut log_sum = 0.0;
    let mut entropy_sum = 0.0;
    let mut uniform_hits = 0.0;
    for (i, row) in examples.iter().enumerate() {
        let task = &row.task;
        let len = task.output_budget();
        rounds
            .entry((task.family, task.split, task.seed, task.round))
            .or_default()
            .push(i);
        let (family_hits, targets) = families.entry((task.family, task.split)).or_default();
        *family_hits += usize::from(row.exact_match);
        *targets.entry(&task.target).or_default() += 1;
        *outputs.entry(&row.generated).or_insert(0) += 1;
        exact += usize::from(row.exact_match);
        target_bytes += len;
        matching_bytes += row
            .generated
            .iter()
            .zip(task.target.as_bytes())
            .filter(|(a, b)| a == b)
            .count();
        adjacent += len.saturating_sub(1);
        repeated += row
            .generated
            .windows(2)
            .filter(|pair| pair[0] == pair[1])
            .count();
        log_sum += row.mean_log_probability * len as f64;
        entropy_sum += row.mean_output_entropy * len as f64;
        uniform_hits += libm::pow(1.0 / VOCAB_SIZE as f64, len as f64);
    }
    let dominant_output_rate = ratio(outputs.values().copied().max().unwrap_or(0), n);
    let family_names: BTreeSet<_> = families.keys().map(|&(family, _)| family).collect();
    let split_names: BTreeSet<_> = families.keys().map(|&(_, split)| split).collect();
    let family = (family_names.len() == 1).then(|| *family_names.first().unwrap());
    let split = (split_names.len() == 1).then(|| *split_names.first().unwrap());
    let mut constant_hits = 0;
    let mut random_hits = 0.0;
    let mut per_family = Vec::new();
    for ((family, split), (hits, targets)) in families {
        let total = targets.values().sum();
        constant_hits += targets.values().max().unwrap();
        random_hits += total as f64 / targets.len() as f64;
        per_family.push(FamilyRate {
            family,
            split,
            task_count: total as u32,
            exact_rate: ratio(hits, total),
        });
    }
    let mut shuffled_hits = 0;
    let mut shuffled_tasks = 0;
    let (mut wins, mut losses) = (0, 0);
    for (key, indices) in &rounds {
        if let Some((observed, control)) = shuffled_pairs(&mut examples, *key, indices) {
            shuffled_tasks += indices.len();
            shuffled_hits += control;
            wins += usize::from(observed > control);
            losses += usize::from(observed < control);
        }
    }
    let exact_rate = ratio(exact, n);
    let constant_exact_rate = ratio(constant_hits, n);
    let random_exact_rate = random_hits / n.max(1) as f64;
    let shuffled_exact_rate = ratio(shuffled_hits, shuffled_tasks);
    let paired_p_value = sign_p(wins, losses);
    let advantage = (exact_rate - constant_exact_rate.max(random_exact_rate)).max(0.0);
    // A round, including all of its counterbalanced prompts, is one bounded observation.
    let baseline_p_value = libm::exp(-2.0 * rounds.len() as f64 * advantage * advantage);
    let evidence = matches!(split, Some(Split::Validation | Split::HeldOut))
        && family.is_some()
        && rounds.len() >= MIN_EVIDENCE_ROUNDS
        && shuffled_tasks == n
        && exact_rate > shuffled_exact_rate
        && paired_p_value.max(baseline_p_value) <= FAMILY_ALPHA
        && is_complete_suite(&examples);
    Profile {
        benchmark_version: BENCHMARK_VERSION.into(),
        generator_version: GENERATOR_VERSION.into(),
        model_id: model_id.into(),
        family,
        split,
        task_count: n as u32,
        target_bytes: target_bytes as u32,
        inference_calls,
        exact_rate,
        mean_log_probability: log_sum / target_bytes.max(1) as f64,
        byte_match_rate: ratio(matching_bytes, target_bytes),
        repetition_rate: ratio(repeated, adjacent),
        dominant_output_rate,
        mean_output_entropy: entropy_sum / target_bytes.max(1) as f64,
        constant_exact_rate,
        random_exact_rate,
        uniform_byte_exact_rate: uniform_hits / n.max(1) as f64,
        shuffled_exact_rate,
        shuffled_task_count: shuffled_tasks as u32,
        paired_rounds: (wins + losses) as u32,
        paired_p_value,
        baseline_p_value,
        evidence,
        per_family,
        examples,
    }
}

/// Compare two independently generated suites for the same frozen model/family.
/// The caller supplies the number of models submitted to this held-out test.
pub fn confirmed(validation: &Profile, held_out: &Profile, finalists: u32) -> bool {
    if finalists == 0 {
        return false;
    }
    let alpha = FAMILY_ALPHA / f64::from(finalists);
    let passes = |p: &Profile| {
        p.benchmark_version == BENCHMARK_VERSION
            && p.generator_version == GENERATOR_VERSION
            && p.evidence
            && p.paired_p_value.max(p.baseline_p_value) <= alpha
    };
    validation.split == Some(Split::Validation)
        && held_out.split == Some(Split::HeldOut)
        && validation.family.is_some()
        && validation.family == held_out.family
        && validation.model_id == held_out.model_id
        && passes(validation)
        && passes(held_out)
}

#[cfg(test)]
mod tests;
