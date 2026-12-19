//! Phase 7.4 byte tasks. The Phase 6 and 7.2–7.3 generators keep their original formats.

pub mod fitness;
pub mod preflight;

use super::Split;
use crate::babel::BabelMind;
use crate::guided::frozen_core::Benchmark;
use crate::inference::DecodeContext;
use crate::tokenizer::greedy;
use serde::Serialize;
use sha2::{Digest, Sha256};

pub const VERSION: &str = "order-balanced-byte-tasks-v1";
const BASE: &[u8; 4] = b"ABCD";
const RECODED_INPUT: &[u8; 4] = b"JKLM";
const RECODED_OUTPUT: &[u8; 4] = b"WXYZ";
const KEYS: [u8; 2] = *b"ab";
const VALUES: usize = BASE.len();
const GROUPS: usize = VALUES * (VALUES - 1);
const ROWS_PER_GROUP: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Condition {
    #[default]
    Base,
    Wording,
    Delimiters,
    Order,
    InputSymbols,
    TargetCoding,
    BothSymbols,
}

impl Condition {
    pub const HELD_OUT: [Self; 7] = [
        Self::Base,
        Self::Wording,
        Self::Delimiters,
        Self::Order,
        Self::InputSymbols,
        Self::TargetCoding,
        Self::BothSymbols,
    ];

    fn input(self) -> &'static [u8; VALUES] {
        match self {
            Self::InputSymbols | Self::BothSymbols => RECODED_INPUT,
            _ => BASE,
        }
    }

    pub fn alphabet(self) -> &'static [u8; VALUES] {
        match self {
            Self::TargetCoding | Self::BothSymbols => RECODED_OUTPUT,
            _ => BASE,
        }
    }

    fn with_codebook(self, prompt: &str) -> String {
        let input = std::str::from_utf8(self.input()).expect("ASCII input alphabet");
        let output = std::str::from_utf8(self.alphabet()).expect("ASCII answer alphabet");
        format!("{input}>{output};{prompt}")
    }
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub prompt: String,
    pub target: u8,
}

#[derive(Debug, Serialize)]
pub struct Tag {
    pub id: String,
    pub rows: Vec<Row>,
}

/// Row order is part of the dataset format and defines the counterfactual groups.
#[derive(Debug, Serialize)]
pub struct Bank {
    version: &'static str,
    benchmark: Benchmark,
    split: Split,
    condition: Condition,
    tags: Vec<Tag>,
}

impl Bank {
    /// Supervised references use additional tags from the discovery format.
    pub fn reference_training(benchmark: Benchmark, seed: u64) -> Self {
        Self::build(
            benchmark,
            Split::Discovery,
            Condition::Base,
            &seed.to_le_bytes(),
            256,
        )
    }

    /// Two retrieval tags in both orders, with the same 96-call cost for each task.
    pub fn discovery(benchmark: Benchmark, seed: u64) -> Self {
        let tags = match benchmark {
            Benchmark::Character => 24,
            Benchmark::Retrieval => 2,
        };
        Self::build(
            benchmark,
            Split::Discovery,
            Condition::Base,
            &seed.to_le_bytes(),
            tags,
        )
    }

    pub fn validation(benchmark: Benchmark, seed: u64) -> Self {
        Self::validation_prefix(benchmark, seed, preflight::TAGS).expect("full public bank")
    }

    pub fn validation_prefix(benchmark: Benchmark, seed: u64, tags: usize) -> Result<Self, String> {
        if !(1..=preflight::TAGS).contains(&tags) {
            return Err("Choose a nonempty prefix of the public validation bank.".into());
        }
        Ok(Self::build(
            benchmark,
            Split::Validation,
            Condition::Base,
            &seed.to_le_bytes(),
            tags,
        ))
    }

    pub fn character_position_probe(seed: u64) -> Self {
        Self::build(
            Benchmark::Character,
            Split::Validation,
            Condition::Order,
            &seed.to_le_bytes(),
            preflight::TAGS,
        )
    }

    pub fn held_out(benchmark: Benchmark, condition: Condition, key: &[u8; 32]) -> Self {
        Self::build(benchmark, Split::HeldOut, condition, key, preflight::TAGS)
    }

    fn build(
        benchmark: Benchmark,
        split: Split,
        condition: Condition,
        seed: &[u8],
        tags: usize,
    ) -> Self {
        let prefix = match split {
            Split::Discovery => "74d",
            Split::Validation => "74v",
            Split::HeldOut => "74h",
        };
        let tags = (0..tags)
            .map(|index| {
                let mut hash = Sha256::new();
                hash.update(VERSION.as_bytes());
                hash.update(prefix.as_bytes());
                hash.update(seed);
                hash.update((index as u32).to_le_bytes());
                let digest = hash.finalize();
                let mut id = prefix.to_owned();
                for byte in &digest[..12] {
                    use std::fmt::Write as _;
                    write!(id, "{byte:02x}").expect("writing to a String");
                }
                let rows = match benchmark {
                    Benchmark::Character => (0..VALUES)
                        .map(|value| character_row(&id, condition, value))
                        .collect(),
                    Benchmark::Retrieval => assignments()
                        .flat_map(|(a, b)| {
                            [
                                (a, b, false, 0),
                                (a, b, false, 1),
                                (a, b, true, 0),
                                (a, b, true, 1),
                            ]
                            .map(|(a, b, reverse, query)| {
                                retrieval_row(&id, condition, [a, b], reverse, query)
                            })
                        })
                        .collect(),
                };
                Tag { id, rows }
            })
            .collect();
        Self {
            version: VERSION,
            benchmark,
            split,
            condition,
            tags,
        }
    }

    pub fn condition(&self) -> Condition {
        self.condition
    }

    pub fn tags(&self) -> &[Tag] {
        &self.tags
    }

    pub fn rows(&self) -> impl Iterator<Item = &Row> {
        self.tags.iter().flat_map(|tag| &tag.rows)
    }

    pub fn evaluate(&self, mind: &BabelMind) -> Evaluation {
        let mut context = DecodeContext::new();
        self.score_predictions(self.rows().map(|row| {
            context.start(&row.prompt);
            greedy(&context.logits(&mind.weights), 0..=u8::MAX)
        }))
        .expect("one prediction per bank row")
    }

    pub fn score_predictions(
        &self,
        predictions: impl IntoIterator<Item = u8>,
    ) -> Result<Evaluation, String> {
        let mut predictions = predictions.into_iter();
        let mut raw = 0;
        let mut paired = 0;
        let mut invariant = 0;
        let mut relevant = 0;
        let mut irrelevant = 0;
        let mut tag_primary = Vec::with_capacity(self.tags.len());
        for tag in &self.tags {
            let correct: Vec<_> = tag
                .rows
                .iter()
                .map(|row| {
                    predictions
                        .next()
                        .map(|output| output == row.target)
                        .ok_or("Missing predictions for benchmark rows.")
                })
                .collect::<Result<_, _>>()?;
            let tag_raw = correct.iter().filter(|&&hit| hit).count();
            raw += tag_raw;

            if self.benchmark == Benchmark::Character {
                relevant += tag_raw * tag_raw.saturating_sub(1) / 2;
                tag_primary.push(tag_raw as f64 / VALUES as f64);
                continue;
            }

            paired += correct
                .chunks_exact(2)
                .filter(|pair| pair.iter().all(|&ok| ok))
                .count();
            let full = correct
                .chunks_exact(ROWS_PER_GROUP)
                .filter(|group| group.iter().all(|&ok| ok))
                .count();
            invariant += full;
            tag_primary.push(full as f64 / GROUPS as f64);

            let hit = |values: [usize; 2], order: usize, query: usize| {
                let [a, b] = values;
                let group = a * (VALUES - 1) + b - usize::from(b > a);
                correct[ROWS_PER_GROUP * group + 2 * order + query]
            };
            for (a, b) in assignments() {
                let values = [a, b];
                for changed in 0..2 {
                    for replacement in values[changed] + 1..VALUES {
                        if replacement == values[1 - changed] {
                            continue;
                        }
                        let mut counterfactual = values;
                        counterfactual[changed] = replacement;
                        for order in 0..2 {
                            relevant += usize::from(
                                hit(values, order, changed) && hit(counterfactual, order, changed),
                            );
                            let query = 1 - changed;
                            irrelevant += usize::from(
                                hit(values, order, query) && hit(counterfactual, order, query),
                            );
                        }
                    }
                }
            }
        }
        if predictions.next().is_some() {
            return Err("Extra predictions beyond benchmark rows.".into());
        }
        let n = self.tags.len();
        let raw_exact = Rate::new(raw, n * self.tags[0].rows.len());
        let metrics = match self.benchmark {
            Benchmark::Character => Metrics {
                raw_exact,
                relevant_value: Rate::new(relevant, n * VALUES * (VALUES - 1) / 2),
                pair_exact: None,
                order_invariant_exact: None,
                query_reaction: None,
                irrelevant_value: None,
            },
            Benchmark::Retrieval => {
                let pairs = Rate::new(paired, n * GROUPS * 2);
                let probes = n * GROUPS * (VALUES - 2) * 2;
                Metrics {
                    raw_exact,
                    pair_exact: Some(pairs),
                    order_invariant_exact: Some(Rate::new(invariant, n * GROUPS)),
                    query_reaction: Some(pairs),
                    relevant_value: Rate::new(relevant, probes),
                    irrelevant_value: Some(Rate::new(irrelevant, probes)),
                }
            }
        };
        Ok(Evaluation {
            metrics,
            tag_primary,
        })
    }
}

fn assignments() -> impl Iterator<Item = (usize, usize)> {
    (0..VALUES).flat_map(|a| (0..VALUES).filter(move |&b| b != a).map(move |b| (a, b)))
}

fn character_row(tag: &str, condition: Condition, value: usize) -> Row {
    let symbol = char::from(condition.input()[value]);
    let prompt = match condition {
        Condition::Wording => format!("Tag {tag}: select [{symbol}]."),
        Condition::Delimiters => format!("e{tag}{{{symbol}}}"),
        Condition::Order => format!("e{symbol}|{tag}="),
        _ => format!("e{tag}|{symbol}="),
    };
    Row {
        prompt: condition.with_codebook(&prompt),
        target: condition.alphabet()[value],
    }
}

fn retrieval_row(
    tag: &str,
    condition: Condition,
    values: [usize; 2],
    reverse: bool,
    query: usize,
) -> Row {
    let [a, b] = values.map(|index| char::from(condition.input()[index]));
    let records = if reverse {
        format!("b{b}a{a}")
    } else {
        format!("a{a}b{b}")
    };
    let key = char::from(KEYS[query]);
    let prompt = match condition {
        Condition::Wording => format!("Tag {tag}: records [{records}]. Look up key {key}."),
        Condition::Delimiters => format!("r{tag}{{{records}?{key}}}"),
        Condition::Order => format!("r{tag}|{key}?{records}="),
        _ => format!("r{tag}|{records}?{key}="),
    };
    Row {
        prompt: condition.with_codebook(&prompt),
        target: condition.alphabet()[values[query]],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Rate {
    pub correct: usize,
    pub total: usize,
}

impl Rate {
    fn new(correct: usize, total: usize) -> Self {
        Self { correct, total }
    }

    pub fn value(self) -> f64 {
        self.correct as f64 / self.total as f64
    }
}

#[derive(Debug, Serialize)]
pub struct Metrics {
    pub raw_exact: Rate,
    pub pair_exact: Option<Rate>,
    pub order_invariant_exact: Option<Rate>,
    pub query_reaction: Option<Rate>,
    pub relevant_value: Rate,
    pub irrelevant_value: Option<Rate>,
}

#[derive(Debug, Serialize)]
pub struct Evaluation {
    pub metrics: Metrics,
    /// Raw exact (character) or four-row exact (retrieval), averaged within each tag.
    pub tag_primary: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use preflight::{Control, control_predictions};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn discovery_contains_both_orders_and_every_distinct_assignment_per_tag() {
        let bank = Bank::discovery(Benchmark::Retrieval, preflight::DISCOVERY_SEED);
        assert_eq!(bank.tags().len(), 2);
        assert_eq!(bank.rows().count(), 96);
        for tag in bank.tags() {
            let mut query_targets = BTreeMap::new();
            let mut assignments = BTreeSet::new();
            for group in tag.rows.chunks_exact(4) {
                let [a, b, same_a, same_b] = [0, 1, 2, 3].map(|i| group[i].target);
                assert_ne!(a, b);
                assert!(assignments.insert((a, b)));
                assert_eq!([a, b], [same_a, same_b]);
                let a = char::from(a);
                let b = char::from(b);
                for (i, row) in group.iter().enumerate() {
                    let query = if i % 2 == 0 { 'a' } else { 'b' };
                    let records = if i < 2 {
                        format!("a{a}b{b}")
                    } else {
                        format!("b{b}a{a}")
                    };
                    assert_eq!(
                        row.prompt,
                        format!("ABCD>ABCD;r{}|{records}?{query}=", tag.id)
                    );
                    *query_targets.entry((i / 2, query, row.target)).or_insert(0) += 1;
                }
            }
            assert_eq!(assignments.len(), 12);
            assert_eq!(query_targets.len(), 16);
            assert!(query_targets.values().all(|&count| count == 3));
        }
    }

    #[test]
    fn exact_and_reaction_counts_require_all_respective_answers() {
        let bank = Bank::build(
            Benchmark::Retrieval,
            Split::Discovery,
            Condition::Base,
            b"fixture",
            1,
        );
        let metrics = |suffixes: &[&str]| {
            bank.score_predictions(bank.rows().map(|row| {
                if suffixes.iter().any(|suffix| row.prompt.ends_with(suffix)) {
                    row.target
                } else {
                    0
                }
            }))
            .unwrap()
            .metrics
        };
        let first = metrics(&["aAbB?a=", "aAbB?b=", "bBaA?a="]);
        assert_eq!(first.raw_exact, Rate::new(3, 48));
        assert_eq!(first.pair_exact, Some(Rate::new(1, 24)));
        assert_eq!(first.query_reaction, first.pair_exact);
        assert_eq!(first.order_invariant_exact, Some(Rate::new(0, 12)));
        let both = metrics(&["aAbB?a=", "aAbB?b=", "bBaA?a=", "bBaA?b="]);
        assert_eq!(both.pair_exact, Some(Rate::new(2, 24)));
        assert_eq!(both.order_invariant_exact, Some(Rate::new(1, 12)));
        assert_eq!(both.relevant_value, Rate::new(0, 48));
        assert_eq!(both.irrelevant_value, Some(Rate::new(0, 48)));
        let relevant = metrics(&["aAbB?a=", "aCbB?a="]);
        let irrelevant = metrics(&["aAbB?a=", "aAbC?a="]);
        assert_eq!(relevant.relevant_value, Rate::new(1, 48));
        assert_eq!(relevant.irrelevant_value, Some(Rate::new(0, 48)));
        assert_eq!(irrelevant.relevant_value, Rate::new(0, 48));
        assert_eq!(irrelevant.irrelevant_value, Some(Rate::new(1, 48)));
        assert!(bank.score_predictions([0; 47]).is_err());
        assert!(bank.score_predictions([0; 49]).is_err());
    }

    #[test]
    fn held_out_factors_are_matched_without_reusing_development_tags() {
        for benchmark in preflight::BENCHMARKS {
            let build = |condition| Bank::build(benchmark, Split::HeldOut, condition, &[23; 32], 3);
            let discovery = Bank::discovery(benchmark, 0);
            let validation = Bank::validation(benchmark, 0);
            let base = build(Condition::Base);
            for condition in Condition::HELD_OUT {
                let bank = build(condition);
                let tag_ids: Vec<_> = bank.tags().iter().map(|tag| &tag.id).collect();
                assert_eq!(
                    tag_ids,
                    base.tags().iter().map(|tag| &tag.id).collect::<Vec<_>>()
                );
                assert!(
                    discovery
                        .tags()
                        .iter()
                        .chain(validation.tags())
                        .all(|tag| !tag_ids.contains(&&tag.id))
                );
                assert_eq!(
                    bank.rows()
                        .map(|row| &row.prompt)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    bank.rows().count()
                );
                for (actual, original) in bank.rows().zip(base.rows()) {
                    let (codebook, body) = actual.prompt.split_once(';').unwrap();
                    let (original_codebook, original_body) =
                        original.prompt.split_once(';').unwrap();
                    assert_eq!(
                        codebook == original_codebook,
                        !matches!(
                            condition,
                            Condition::InputSymbols
                                | Condition::TargetCoding
                                | Condition::BothSymbols
                        )
                    );
                    assert_eq!(
                        body == original_body,
                        matches!(condition, Condition::Base | Condition::TargetCoding)
                    );
                    assert_eq!(
                        actual.target == original.target,
                        !matches!(condition, Condition::TargetCoding | Condition::BothSymbols)
                    );
                    assert!(actual.prompt.len() <= crate::CONTEXT_LENGTH);
                }
                let predictions = control_predictions(&bank, Control::Oracle, 0).unwrap();
                let score = bank.score_predictions(predictions).unwrap();
                assert!(score.tag_primary.iter().all(|&rate| rate == 1.0));
                if benchmark == Benchmark::Retrieval {
                    for control in [
                        Control::FirstValue,
                        Control::FixedPosition,
                        Control::UppercaseQuery,
                    ] {
                        let predictions = control_predictions(&bank, control, 0).unwrap();
                        assert!(
                            bank.score_predictions(predictions)
                                .unwrap()
                                .tag_primary
                                .iter()
                                .all(|&rate| rate <= 1.0 / 12.0)
                        );
                    }
                }
            }
        }
    }
}
