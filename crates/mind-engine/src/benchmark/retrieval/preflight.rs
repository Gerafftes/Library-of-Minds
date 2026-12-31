//! Matched shortcut controls and a preregistered tag-level decision rule.

use super::{Bank, Condition, Metrics, Rate, VERSION};
use crate::benchmark::Split;
use crate::guided::frozen_core::Benchmark;
use crate::rng::NumpyRng;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

pub const DISCOVERY_SEED: u64 = 74_101;
pub const VALIDATION_SEED: u64 = 74_201;
pub const CONTROL_SEED: u64 = 74_301;
pub const TAGS: usize = 1_024;
pub const BENCHMARKS: [Benchmark; 2] = [Benchmark::Character, Benchmark::Retrieval];
pub const MODELS_PER_TASK: usize = 8 * 3 + 3 + 1;
pub const METHOD_PAIRS: usize = 18;
pub const METHOD_CONTRASTS_PER_TASK: usize = 11;
const MODEL_BANK_TESTS: usize = BENCHMARKS.len() * MODELS_PER_TASK * Condition::HELD_OUT.len();
const METHOD_TESTS: usize = BENCHMARKS.len() * METHOD_CONTRASTS_PER_TASK;
const ALPHA: f64 = 0.05;
const BETA: f64 = 0.10;
const MIN_GAIN: f64 = 0.10;
const POWERED_GAIN: f64 = 0.20;
const CONTROL_ALPHA: f64 = 0.01;
const CONTROL_TESTS: f64 = 2.0 * (2.0 + 6.0); // Two random controls on both validation banks.

#[derive(Debug, Serialize)]
pub struct Rules {
    pub retrieval_baseline: f64,
    pub character_baseline: f64,
    pub minimum_gain: f64,
    pub powered_gain: f64,
    pub family_alpha: f64,
    pub per_test_alpha: f64,
    pub target_power: f64,
    pub minimum_independent_tags: usize,
    pub reserved_tags_per_bank: usize,
    pub model_bank_tests: usize,
    pub method_tests: usize,
    pub paired_trials_per_method_test: usize,
    pub minimum_method_wins: usize,
    pub primary_radius: f64,
}

pub fn rules() -> Rules {
    let alpha = ALPHA / (MODEL_BANK_TESTS + METHOD_TESTS) as f64;
    let required = (libm::sqrt(libm::log(1.0 / alpha)) + libm::sqrt(libm::log(1.0 / BETA)))
        / (POWERED_GAIN - MIN_GAIN);
    let minimum_method_wins = (0..=METHOD_PAIRS)
        .find(|&wins| method_p_value(wins) <= alpha)
        .expect("enough paired trials for the planned comparisons");
    Rules {
        retrieval_baseline: baseline(Benchmark::Retrieval),
        character_baseline: baseline(Benchmark::Character),
        minimum_gain: MIN_GAIN,
        powered_gain: POWERED_GAIN,
        family_alpha: ALPHA,
        per_test_alpha: alpha,
        target_power: 1.0 - BETA,
        minimum_independent_tags: libm::ceil(required * required / 2.0) as usize,
        reserved_tags_per_bank: TAGS,
        model_bank_tests: MODEL_BANK_TESTS,
        method_tests: METHOD_TESTS,
        paired_trials_per_method_test: METHOD_PAIRS,
        minimum_method_wins,
        primary_radius: radius(alpha, TAGS),
    }
}

fn radius(alpha: f64, n: usize) -> f64 {
    libm::sqrt(libm::log(1.0 / alpha) / (2.0 * n as f64))
}

pub fn baseline(benchmark: Benchmark) -> f64 {
    match benchmark {
        Benchmark::Character => 1.0 / 4.0,
        Benchmark::Retrieval => 1.0 / 12.0,
    }
}

pub fn lower_bound(tag_primary: &[f64]) -> Result<f64, String> {
    let plan = rules();
    if tag_primary.len() != plan.reserved_tags_per_bank
        || tag_primary.iter().any(|score| !(0.0..=1.0).contains(score))
    {
        return Err("Supply one finite primary rate per reserved independent tag.".into());
    }
    let mean = tag_primary.iter().sum::<f64>() / tag_primary.len() as f64;
    Ok((mean - plan.primary_radius).max(0.0))
}

pub fn qualifies(benchmark: Benchmark, tag_primary: &[f64]) -> Result<bool, String> {
    Ok(lower_bound(tag_primary)? > baseline(benchmark) + MIN_GAIN)
}

#[derive(Debug, Serialize)]
pub struct MethodDecision {
    pub practical_wins: usize,
    pub p_value: f64,
    pub qualifies: bool,
}

/// Exact one-sided test of exceeding a prespecified margin in more than half
/// of the independent paired trials. Ties and gains at the margin count as losses.
pub fn compare_method(gains: &[f64], margin: f64) -> Result<MethodDecision, String> {
    if gains.len() != METHOD_PAIRS
        || gains.iter().any(|gain| !gain.is_finite())
        || !margin.is_finite()
        || margin < 0.0
    {
        return Err("Supply all planned finite paired gains and a nonnegative margin.".into());
    }
    let practical_wins = gains.iter().filter(|&&gain| gain > margin).count();
    let p_value = method_p_value(practical_wins);
    Ok(MethodDecision {
        practical_wins,
        p_value,
        qualifies: p_value <= rules().per_test_alpha,
    })
}

fn method_p_value(wins: usize) -> f64 {
    let mut coefficient = 1;
    let mut tail = 0;
    for k in 0..=METHOD_PAIRS {
        if k >= wins {
            tail += coefficient;
        }
        coefficient = coefficient * (METHOD_PAIRS - k) / (k + 1);
    }
    tail as f64 / (1_u64 << METHOD_PAIRS) as f64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Control {
    UniformByte,
    RandomValid,
    Constant(u8),
    FirstValue,
    FixedPosition,
    UppercaseQuery,
    Oracle,
}

struct Records {
    query: u8,
    keys: [u8; 2],
    values: [u8; 2],
}

// The oracle reads the displayed codebook and records without using the label.
fn parse_records(prompt: &str, condition: Condition) -> Option<Records> {
    let (records, query) = match condition {
        Condition::Wording => prompt
            .split_once(": records [")?
            .1
            .strip_suffix('.')?
            .split_once("]. Look up key ")?,
        Condition::Delimiters => prompt
            .split_once('{')?
            .1
            .strip_suffix('}')?
            .split_once('?')?,
        Condition::Order => {
            let (query, records) = prompt
                .split_once('|')?
                .1
                .strip_suffix('=')?
                .split_once('?')?;
            (records, query)
        }
        _ => prompt
            .split_once('|')?
            .1
            .strip_suffix('=')?
            .split_once('?')?,
    };
    let &[key1, value1, key2, value2] = records.as_bytes() else {
        return None;
    };
    let &[query] = query.as_bytes() else {
        return None;
    };
    Some(Records {
        query,
        keys: [key1, key2],
        values: [value1, value2],
    })
}

fn parse_symbol(prompt: &str, condition: Condition) -> Option<u8> {
    let field = match condition {
        Condition::Wording => prompt.split_once('[')?.1.strip_suffix("].")?,
        Condition::Delimiters => prompt.split_once('{')?.1.strip_suffix('}')?,
        Condition::Order => prompt.strip_prefix('e')?.split_once('|')?.0,
        _ => prompt.split_once('|')?.1.strip_suffix('=')?,
    };
    let &[value] = field.as_bytes() else {
        return None;
    };
    Some(value)
}

pub fn control_predictions(bank: &Bank, control: Control, seed: u64) -> Result<Vec<u8>, String> {
    let condition = bank.condition();
    let mut rng = NumpyRng::new(seed);
    bank.rows()
        .map(|row| {
            let (codebook, prompt) = row
                .prompt
                .split_once(';')
                .ok_or("Missing prompt codebook.")?;
            let recode = |value| {
                let (input, output) = codebook.split_once('>')?;
                input
                    .bytes()
                    .zip(output.bytes())
                    .find_map(|(source, target)| (source == value).then_some(target))
            };
            let value = match control {
                Control::UniformByte => Some(rng.next_u64() as u8),
                Control::RandomValid => Some(condition.alphabet()[(rng.next_u64() & 3) as usize]),
                Control::Constant(byte) => Some(byte),
                _ if bank.benchmark == Benchmark::Character => {
                    let symbol = parse_symbol(prompt, condition);
                    match control {
                        Control::Oracle => symbol.and_then(recode),
                        Control::UppercaseQuery => Some(b'?'),
                        _ => symbol,
                    }
                }
                _ => parse_records(prompt, condition).and_then(|records| match control {
                    Control::FirstValue => Some(records.values[0]),
                    Control::FixedPosition => {
                        Some(records.values[usize::from(records.query == b'b')])
                    }
                    Control::UppercaseQuery => Some(records.query.to_ascii_uppercase()),
                    Control::Oracle => records
                        .keys
                        .iter()
                        .position(|&key| key == records.query)
                        .and_then(|index| recode(records.values[index])),
                    _ => unreachable!("random and constant controls already handled"),
                }),
            };
            value.ok_or_else(|| "Control cannot parse a generated benchmark prompt.".into())
        })
        .collect()
}

fn expected(benchmark: Benchmark, control: Control) -> BTreeMap<&'static str, f64> {
    let random = match control {
        Control::UniformByte => Some(1.0 / 256.0),
        Control::RandomValid => Some(1.0 / 4.0),
        _ => None,
    };
    if benchmark == Benchmark::Character {
        let (raw, relevant) = random.map_or_else(
            || match control {
                Control::Oracle | Control::FirstValue | Control::FixedPosition => (1.0, 1.0),
                Control::Constant(byte) if super::BASE.contains(&byte) => (0.25, 0.0),
                _ => (0.0, 0.0),
            },
            |p| (p, p * p),
        );
        return BTreeMap::from([("raw_exact", raw), ("relevant_value", relevant)]);
    }
    let (raw, pair, order, relevant, irrelevant) = random.map_or_else(
        || match control {
            Control::Oracle => (1.0, 1.0, 1.0, 1.0, 1.0),
            Control::FirstValue => (0.5, 0.0, 0.0, 0.5, 0.5),
            Control::FixedPosition => (0.5, 0.5, 0.0, 0.5, 0.5),
            Control::UppercaseQuery => (0.25, 1.0 / 12.0, 1.0 / 12.0, 0.0, 0.25),
            Control::Constant(byte) if super::BASE.contains(&byte) => (0.25, 0.0, 0.0, 0.0, 0.25),
            _ => (0.0, 0.0, 0.0, 0.0, 0.0),
        },
        |p| (p, p * p, p * p * p * p, p * p, p * p),
    );
    BTreeMap::from([
        ("raw_exact", raw),
        ("pair_exact", pair),
        ("order_invariant_exact", order),
        ("query_reaction", pair),
        ("relevant_value", relevant),
        ("irrelevant_value", irrelevant),
    ])
}

fn measured(metrics: Metrics) -> BTreeMap<&'static str, Rate> {
    [
        ("raw_exact", Some(metrics.raw_exact)),
        ("pair_exact", metrics.pair_exact),
        ("order_invariant_exact", metrics.order_invariant_exact),
        ("query_reaction", metrics.query_reaction),
        ("relevant_value", Some(metrics.relevant_value)),
        ("irrelevant_value", metrics.irrelevant_value),
    ]
    .into_iter()
    .filter_map(|(name, rate)| rate.map(|rate| (name, rate)))
    .collect()
}

#[derive(Debug, Serialize)]
struct ControlCheck {
    control: Control,
    observed: BTreeMap<&'static str, Rate>,
    expected: BTreeMap<&'static str, f64>,
    tolerance: Option<f64>,
    primary_lower_bound: Option<f64>,
    qualifies: Option<bool>,
}

#[derive(Debug, Serialize)]
struct BankCheck {
    benchmark: Benchmark,
    split: Split,
    tags: usize,
    rows: usize,
    controls: Vec<ControlCheck>,
}

#[derive(Debug, Serialize)]
pub struct Preflight {
    dataset_version: &'static str,
    discovery_seed: u64,
    validation_seed: u64,
    control_seed: u64,
    rules: Rules,
    banks: Vec<BankCheck>,
}

pub fn run() -> Result<Preflight, String> {
    let rules = rules();
    if rules.minimum_independent_tags > TAGS {
        return Err("The reserved design has insufficient independent tags.".into());
    }
    let mut banks = Vec::new();
    for benchmark in BENCHMARKS {
        let discovery = Bank::discovery(benchmark, DISCOVERY_SEED);
        let validation = Bank::validation(benchmark, VALIDATION_SEED);
        let mut seen = BTreeSet::new();
        for bank in [&discovery, &validation] {
            if bank.rows().any(|row| !seen.insert(row.prompt.as_str())) {
                return Err("Repeated prompt within or between development banks.".into());
            }
            banks.push(check_bank(bank)?);
        }
    }
    Ok(Preflight {
        dataset_version: VERSION,
        discovery_seed: DISCOVERY_SEED,
        validation_seed: VALIDATION_SEED,
        control_seed: CONTROL_SEED,
        rules,
        banks,
    })
}

fn check_bank(bank: &Bank) -> Result<BankCheck, String> {
    let controls = [
        Control::UniformByte,
        Control::RandomValid,
        Control::FirstValue,
        Control::FixedPosition,
        Control::UppercaseQuery,
        Control::Oracle,
    ]
    .into_iter()
    .chain(
        bank.condition()
            .alphabet()
            .iter()
            .copied()
            .chain([0])
            .map(Control::Constant),
    );
    let validation = bank.split == Split::Validation;
    let mut checks = Vec::new();
    for (index, control) in controls.enumerate() {
        let evaluation = bank.score_predictions(control_predictions(
            bank,
            control,
            CONTROL_SEED + index as u64,
        )?)?;
        let observed = measured(evaluation.metrics);
        let expected = expected(bank.benchmark, control);
        let random = matches!(control, Control::UniformByte | Control::RandomValid);
        let tolerance = match (random, validation) {
            (false, _) => Some(1e-12),
            (true, true) => Some(radius(
                CONTROL_ALPHA / (2.0 * CONTROL_TESTS),
                bank.tags.len(),
            )),
            (true, false) => None, // Discovery is too small to validate a chance frequency.
        };
        if observed.keys().ne(expected.keys())
            || tolerance.is_some_and(|tol| {
                observed
                    .iter()
                    .any(|(metric, rate)| (rate.value() - expected[metric]).abs() > tol)
            })
        {
            return Err(format!(
                "{:?} {:?}: {control:?} differs from its expected metrics.",
                bank.benchmark, bank.split
            ));
        }
        let (lower, passes) = if validation {
            let passes = qualifies(bank.benchmark, &evaluation.tag_primary)?;
            let should_pass = match bank.benchmark {
                Benchmark::Retrieval => control == Control::Oracle,
                Benchmark::Character => matches!(
                    control,
                    Control::Oracle | Control::FirstValue | Control::FixedPosition
                ),
            };
            if passes != should_pass {
                return Err(format!(
                    "{control:?} disagrees with the preregistered {:?} decision.",
                    bank.benchmark
                ));
            }
            (Some(lower_bound(&evaluation.tag_primary)?), Some(passes))
        } else {
            (None, None)
        };
        checks.push(ControlCheck {
            control,
            observed,
            expected,
            tolerance,
            primary_lower_bound: lower,
            qualifies: passes,
        });
    }
    Ok(BankCheck {
        benchmark: bank.benchmark,
        split: bank.split,
        tags: bank.tags().len(),
        rows: bank.rows().count(),
        controls: checks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_report_matches_the_control_run() {
        let expected = include_str!("../../../../../docs/results/phase7-4/preflight.json");
        let expected: serde_json::Value = serde_json::from_str(expected).unwrap();
        assert_eq!(serde_json::to_value(run().unwrap()).unwrap(), expected);
    }

    #[test]
    fn preregistered_decisions_use_tags_and_practical_paired_wins() {
        let plan = rules();
        assert_eq!((plan.model_bank_tests, plan.method_tests), (392, 22));
        assert_eq!(plan.minimum_independent_tags, 1022);
        assert_eq!(plan.minimum_method_wins, 17);
        assert!(qualifies(Benchmark::Retrieval, &[1.0; TAGS]).unwrap());
        assert!(!qualifies(Benchmark::Retrieval, &[1.0 / 12.0; TAGS]).unwrap());
        assert!(!qualifies(Benchmark::Retrieval, &[0.20; TAGS]).unwrap());
        assert!(lower_bound(&[1.0; TAGS - 1]).is_err());
        assert!(lower_bound(&[f64::NAN; TAGS]).is_err());
        let mut gains = [0.2; METHOD_PAIRS];
        gains[0] = 0.1;
        assert!(compare_method(&gains, 0.1).unwrap().qualifies);
        gains[1] = -0.3;
        assert!(!compare_method(&gains, 0.1).unwrap().qualifies);
        assert!(compare_method(&gains[1..], 0.1).is_err());
    }
}
