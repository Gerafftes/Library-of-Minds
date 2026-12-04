//! Balanced byte tasks with disjoint banks for training and independent evaluation.
use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{Example, Family, Profile, Split, Task, evaluate_weights, inference_budget, summarize};
use crate::{CONTEXT_LENGTH, Weights, babel::BabelMind, rng::splitmix_finalize};

pub const VERSION: &str = "byte-capability-profile-v2";
pub const GENERATOR: &str = "partitioned-byte-tasks-v2";
pub const TRAIN_ROUNDS: u32 = 256;
/// Use a disjoint second bank for a separate, preregistered study.
pub const SECOND_INDEPENDENT_BANK: u32 = 1 << 31;
pub const FAMILIES: [Family; 6] = [
    Family::Character,
    Family::Copy,
    Family::Pattern,
    Family::Arithmetic,
    Family::Logic,
    Family::Combined,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    Train,
    Discovery,
    Validation,
    Interpolation,
    Extrapolation,
}

impl Partition {
    fn split(self) -> Split {
        match self {
            Self::Train | Self::Discovery => Split::Discovery,
            Self::Validation => Split::Validation,
            Self::Interpolation | Self::Extrapolation => Split::HeldOut,
        }
    }

    fn independent(self) -> bool {
        matches!(
            self,
            Self::Validation | Self::Interpolation | Self::Extrapolation
        )
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Suite {
    pub family: Family,
    pub partition: Partition,
    pub seed: u32,
    pub rounds: u32,
}

impl Suite {
    pub fn tasks(self) -> Result<Vec<Task>, String> {
        let limit = if self.partition == Partition::Train {
            TRAIN_ROUNDS
        } else {
            super::MAX_ROUNDS
        };
        if !FAMILIES.contains(&self.family) || !(1..=limit).contains(&self.rounds) {
            return Err(format!("Choose a V2 family and 1–{limit} rounds."));
        }
        let classes = match self.family {
            Family::Logic => 2,
            Family::Arithmetic => 10,
            _ => 4,
        };
        let extrapolate = self.partition == Partition::Extrapolation;
        let mut variants: Vec<_> = (0..TRAIN_ROUNDS).collect();
        variants.sort_by_cached_key(|&draw| order_key(self.seed, self.family, draw));
        let mut tasks = Vec::new();
        for (round, draw) in variants.into_iter().take(self.rounds as usize).enumerate() {
            // A bijection of (draw, partition) gives every role its own instance bank.
            let bank = if self.partition.independent() && self.seed & SECOND_INDEPENDENT_BANK != 0 {
                2048
            } else {
                0
            };
            let instance = bank + ((5 * draw + self.partition as u32) * 1597 + 43) % 2048;
            let mut labels: Vec<_> = (0..classes).collect();
            labels.sort_by_cached_key(|&class| order_key(self.seed ^ instance, self.family, class));
            for class in labels {
                let (prompt, target) = example(self.family, instance, class as usize, extrapolate);
                if prompt.len() + target.len() > CONTEXT_LENGTH {
                    return Err("V2 task exceeds the byte context.".into());
                }
                tasks.push(Task {
                    family: self.family,
                    split: self.partition.split(),
                    seed: self.seed,
                    round: round as u32,
                    prompt,
                    target,
                });
            }
        }
        Ok(tasks)
    }
}

fn order_key(seed: u32, family: Family, value: u32) -> u64 {
    splitmix_finalize((u64::from(seed) << 32) ^ ((family as u64 + 1) << 24) ^ u64::from(value))
}

fn example(family: Family, instance: u32, class: usize, extrapolate: bool) -> (String, String) {
    let alphabet = if extrapolate { b"WXYZ" } else { b"ABCD" };
    let letter = |i: usize| char::from(alphabet[i % alphabet.len()]);
    let tag = format!("{instance:03x}");
    let form = splitmix_finalize(u64::from(instance));
    let alternate = form & 1 == 0;
    let word = || {
        let len = if extrapolate {
            4
        } else {
            2 + ((form >> 1) & 1) as usize
        };
        std::iter::once(letter(class))
            .chain((1..len).map(|i| letter((form >> (2 * i + 2)) as usize)))
            .collect::<String>()
    };
    match family {
        Family::Character => {
            let symbol = letter(class);
            let prompt = if extrapolate {
                format!("Repeat [{symbol}] for {tag}: ")
            } else if alternate {
                format!("e{tag}|{symbol}=")
            } else {
                format!("e:{tag}<{symbol}>")
            };
            (prompt, symbol.to_string())
        }
        Family::Copy => {
            let word = word();
            let prompt = if extrapolate {
                format!("For {tag}, copy the word [{word}]: ")
            } else if alternate {
                format!("c{tag}|{word}=")
            } else {
                format!("c:{tag}<{word}>")
            };
            (prompt, word)
        }
        Family::Pattern => {
            let period = if extrapolate {
                3 + usize::from(alternate)
            } else {
                2
            };
            let stride = if alternate { 1 } else { 3 };
            let cycle: Vec<_> = (0..period).map(|i| letter(class + i * stride)).collect();
            let shown: String = cycle
                .iter()
                .cycle()
                .take(period * 2 + usize::from(alternate))
                .collect();
            let target = cycle
                .iter()
                .cycle()
                .skip(shown.len())
                .take(period)
                .collect();
            let prompt = if extrapolate {
                format!("Continue the cycle for {tag}: {shown} => ")
            } else if alternate {
                format!("p{tag}|{shown}=")
            } else {
                format!("p:{tag}<{shown}>")
            };
            (prompt, target)
        }
        Family::Arithmetic => {
            let a = instance + if extrapolate { 10_000 } else { 1 };
            let b = ((class as u32 + 10 - a % 10) % 10) + 10 * ((form >> 10) as u32 % 10);
            let prompt = if extrapolate {
                format!("Ones digit of {a} plus {b}? ")
            } else if alternate {
                format!("u({a}+{b})=")
            } else {
                format!("units:{a}+{b}>")
            };
            (prompt, ((a + b) % 10).to_string())
        }
        Family::Logic | Family::Combined => {
            let expected = if family == Family::Combined {
                // Both truth classes appear twice per round, with their roles rotating.
                (class + (form >> 3) as usize) % 2
            } else {
                class
            };
            let inner = expected ^ usize::from(extrapolate);
            let clauses = if inner == 0 {
                ["0&1", "1^1", "0|0", "1&0", "0^0", "0&0"]
            } else {
                ["1|0", "0^1", "1&1", "0|1", "1^0", "1|1"]
            };
            let clause = clauses[(form >> 1) as usize % clauses.len()];
            let expression = if extrapolate {
                format!("!({clause})")
            } else {
                clause.into()
            };
            if family == Family::Combined {
                let word = word();
                (
                    format!("both {tag}[{word}];{expression}>"),
                    format!("{word}{expected}"),
                )
            } else {
                let prompt = if extrapolate {
                    format!("For {tag}, evaluate {expression} as 0 or 1: ")
                } else if alternate {
                    format!("b{tag}|{expression}=")
                } else {
                    format!("b:{tag}<{expression}>")
                };
                (prompt, expected.to_string())
            }
        }
        _ => unreachable!("V2 family validated"),
    }
}

/// Check prompt identity, regardless of split labels, seeds, or targets.
pub fn assert_disjoint<'a>(suites: impl IntoIterator<Item = &'a [Task]>) -> Result<(), String> {
    let mut seen = HashSet::new();
    if suites
        .into_iter()
        .flatten()
        .any(|task| !seen.insert(task.prompt.as_str()))
    {
        return Err("A prompt occurs more than once across the supplied datasets.".into());
    }
    Ok(())
}

pub fn evaluate_discovery(mind: &BabelMind, tasks: &[Task]) -> Profile {
    versioned(evaluate_weights(&mind.weights, mind.model_id(), tasks))
}

fn versioned(mut profile: Profile) -> Profile {
    profile.benchmark_version = VERSION.into();
    profile.generator_version = GENERATOR.into();
    profile.evidence = false;
    profile
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Controls {
    pub perfect_p_value: f64,
    pub constant_exact: f64,
    pub random_answer_expected: f64,
    pub random_answer_observed: f64,
    pub uniform_byte_expected: f64,
    pub alpha: f64,
}

fn control_profile(tasks: &[Task], id: &str, answer: impl Fn(usize, &Task) -> Vec<u8>) -> Profile {
    let examples = tasks
        .iter()
        .enumerate()
        .map(|(i, task)| {
            let generated = answer(i, task);
            Example {
                task: task.clone(),
                exact_match: generated == task.target.as_bytes(),
                generated,
                mean_log_probability: 0.0,
                mean_output_entropy: 0.0,
                shuffled_target: None,
            }
        })
        .collect();
    summarize(id, examples, 0)
}

fn oracle(task: &Task) -> Option<String> {
    let prompt = task.prompt.as_str();
    let bracketed = |left, right| Some(prompt.split_once(left)?.1.split_once(right)?.0);
    let compact = || bracketed('<', '>').or_else(|| prompt.split_once('|')?.1.strip_suffix('='));
    let boolean = |expr: &str| {
        let inversion = expr.starts_with("!(");
        let expr = if inversion {
            expr.strip_prefix("!(")?.strip_suffix(')')?
        } else {
            expr
        };
        let [a, op, b] = *expr.as_bytes() else {
            return None;
        };
        let a = a == b'1';
        let b = b == b'1';
        let result = match op {
            b'&' => a && b,
            b'|' => a || b,
            b'^' => a ^ b,
            _ => return None,
        };
        Some(u8::from(result ^ inversion).to_string())
    };
    match task.family {
        Family::Character | Family::Copy => Some(bracketed('[', ']').or_else(compact)?.into()),
        Family::Pattern => {
            let shown = if prompt.starts_with("Continue ") {
                prompt.split_once(": ")?.1.strip_suffix(" => ")?
            } else {
                compact()?
            }
            .as_bytes();
            let period = (1..=4).find(|&n| {
                n <= shown.len() / 2
                    && shown
                        .iter()
                        .enumerate()
                        .all(|(i, byte)| *byte == shown[i % n])
            })?;
            Some(
                (shown.len()..shown.len() + period)
                    .map(|i| char::from(shown[i % period]))
                    .collect(),
            )
        }
        Family::Arithmetic => {
            let mut numbers = prompt
                .split(|ch: char| !ch.is_ascii_digit())
                .filter(|s| !s.is_empty());
            let a = numbers.next()?.parse::<u32>().ok()?;
            let b = numbers.next()?.parse::<u32>().ok()?;
            Some(((a + b) % 10).to_string())
        }
        Family::Logic => boolean(if let Some((_, rest)) = prompt.split_once("evaluate ") {
            rest.split_once(" as ")?.0
        } else {
            // The first pipe separates the task ID even when the expression contains OR.
            compact()?
        }),
        Family::Combined => {
            let word = bracketed('[', ']')?;
            let expr = prompt.split_once(';')?.1.strip_suffix('>')?;
            Some(format!("{word}{}", boolean(expr)?))
        }
        _ => None,
    }
}

/// Call before evaluating any independent split. Count all planned comparisons in the correction.
pub fn preflight(suite: Suite, comparisons: u32) -> Result<Controls, String> {
    if !suite.partition.independent() || comparisons == 0 || suite.rounds < 16 {
        return Err(
            "Independent tests require 16 or more full rounds and a comparison count.".into(),
        );
    }
    let tasks = suite.tasks()?;
    assert_disjoint([tasks.as_slice()])?;
    let perfect = control_profile(&tasks, "algorithmic-oracle", |_, t| {
        oracle(t).unwrap_or_default().into_bytes()
    });
    let mut frequencies = BTreeMap::new();
    for task in &tasks {
        *frequencies.entry(task.target.as_str()).or_insert(0_u32) += 1;
    }
    let constant = frequencies
        .iter()
        .max_by_key(|(_, count)| *count)
        .unwrap()
        .0;
    let constant_result = control_profile(&tasks, "constant", |_, _| constant.as_bytes().into());
    let labels: Vec<_> = frequencies.keys().collect();
    let random_result = control_profile(&tasks, "random", |i, _| {
        let draw = order_key(suite.seed ^ 0x7d12_aeff, suite.family, i as u32) as u128;
        labels[((draw * labels.len() as u128) >> 64) as usize]
            .as_bytes()
            .into()
    });
    let alpha = 0.01 / f64::from(comparisons);
    let perfect_p_value = perfect.paired_p_value.max(perfect.baseline_p_value);
    if perfect.exact_rate != 1.0
        || perfect.shuffled_task_count != perfect.task_count
        || perfect_p_value > alpha
    {
        return Err(format!(
            "Perfect control cannot pass: p={perfect_p_value:.6e}, alpha={alpha:.6e}. Increase rounds."
        ));
    }
    Ok(Controls {
        perfect_p_value,
        alpha,
        constant_exact: constant_result.exact_rate,
        random_answer_expected: perfect.random_exact_rate,
        random_answer_observed: random_result.exact_rate,
        uniform_byte_expected: perfect.uniform_byte_exact_rate,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResultV2 {
    pub suite: Suite,
    pub controls: Controls,
    pub profile: Profile,
    pub exact_ci95: [f64; 2],
    pub advantage_over_baseline: f64,
    pub qualified: bool,
}

pub fn assess(mind: &BabelMind, suite: Suite, comparisons: u32) -> Result<ResultV2, String> {
    assess_weights(&mind.weights, mind.model_id(), suite, comparisons)
}

pub fn assess_weights(
    weights: &Weights,
    model_id: &str,
    suite: Suite,
    comparisons: u32,
) -> Result<ResultV2, String> {
    let controls = preflight(suite, comparisons)?;
    let tasks = suite.tasks()?;
    let profile = versioned(evaluate_weights(weights, model_id, &tasks));
    debug_assert_eq!(profile.inference_calls, inference_budget(&tasks));
    let radius = libm::sqrt(libm::log(40.0) / (2.0 * f64::from(suite.rounds)));
    let exact_ci95 = [
        (profile.exact_rate - radius).max(0.0),
        (profile.exact_rate + radius).min(1.0),
    ];
    let advantage_over_baseline =
        profile.exact_rate - controls.constant_exact.max(controls.random_answer_expected);
    let qualified = advantage_over_baseline > 0.0
        && profile.exact_rate > profile.shuffled_exact_rate
        && profile.paired_p_value.max(profile.baseline_p_value) <= controls.alpha;
    Ok(ResultV2 {
        suite,
        controls,
        profile,
        exact_ci95,
        advantage_over_baseline,
        qualified,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_roles_are_disjoint_balanced_and_context_safe() {
        for family in FAMILIES {
            let sets: Vec<_> = [
                Partition::Train,
                Partition::Discovery,
                Partition::Validation,
                Partition::Interpolation,
                Partition::Extrapolation,
            ]
            .into_iter()
            .map(|partition| {
                Suite {
                    family,
                    partition,
                    seed: 98,
                    rounds: 64,
                }
                .tasks()
                .unwrap()
            })
            .collect();
            assert_disjoint(sets.iter().map(Vec::as_slice)).unwrap();
            assert!(assert_disjoint([sets[0].as_slice(), sets[0].as_slice()]).is_err());
            for tasks in sets {
                assert!(
                    tasks
                        .iter()
                        .all(|task| oracle(task).as_deref() == Some(&task.target))
                );
                for round in tasks.chunk_by(|a, b| a.round == b.round) {
                    assert_eq!(
                        round
                            .iter()
                            .map(|t| &t.target)
                            .collect::<HashSet<_>>()
                            .len(),
                        round.len()
                    );
                    assert!(
                        round
                            .iter()
                            .all(|t| t.prompt.len() + t.target.len() <= CONTEXT_LENGTH)
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_underpowered_design_and_reports_controls() {
        let suite = Suite {
            family: Family::Logic,
            partition: Partition::Interpolation,
            seed: 99,
            rounds: 16,
        };
        assert!(preflight(suite, 240).is_err());
        let control = preflight(
            Suite {
                rounds: 64,
                ..suite
            },
            240,
        )
        .unwrap();
        assert_eq!(control.constant_exact, 0.5);
        assert_eq!(control.random_answer_expected, 0.5);
        assert!(control.perfect_p_value < control.alpha);
    }
}
