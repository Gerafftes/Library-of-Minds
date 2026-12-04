//! Resumable search over v1 and Complete Babel minds.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::babel::{self, BabelAddress, BabelMind};
use crate::inference::DecodeContext;
use crate::rng::{SPLITMIX_GAMMA, splitmix_finalize};
use crate::tokenizer::greedy;
use crate::{Mind, VOCAB_SIZE, Weights, create_model};

pub const RANDOM_SAMPLER_VERSION: &str = "splitmix64-permutation-v1";
pub const SEQUENTIAL_SAMPLER_VERSION: &str = "sequential-u64-v1";
pub const MAX_TARGET_BYTES: usize = 1024;
pub const MAX_RESULTS: u32 = 1000;
pub const MAX_BABEL_RESULTS: u32 = (8 * 1024 * 1024 / babel::ADDRESS_BYTES) as u32;
const MAX_WORK_UNITS: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchStrategy {
    Random { seed: u64 },
    Sequential { start: u64 },
}

impl SearchStrategy {
    pub fn version(self) -> &'static str {
        match self {
            Self::Random { .. } => RANDOM_SAMPLER_VERSION,
            Self::Sequential { .. } => SEQUENTIAL_SAMPLER_VERSION,
        }
    }

    /// Return the address at a one-based run position.
    pub fn address_at(self, position: u32) -> Option<u64> {
        let offset = u64::from(position.checked_sub(1)?);
        match self {
            Self::Random { seed } => {
                // Odd multipliers and xor-shifts permute u64 without repeats.
                Some(splitmix_finalize(
                    seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(offset + 1)),
                ))
            }
            Self::Sequential { start } => start.checked_add(offset),
        }
    }
}

#[derive(Debug)]
pub enum BabelSearchStrategy {
    Random { seed: u64 },
    Sequential { start: BabelAddress },
}

impl BabelSearchStrategy {
    pub fn version(&self) -> &'static str {
        match self {
            Self::Random { .. } => babel::RANDOM_SAMPLER_VERSION,
            Self::Sequential { .. } => babel::SEQUENTIAL_SAMPLER_VERSION,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    Exact,
    Probability,
}

#[derive(Debug)]
pub struct SearchConfig {
    pub prompt: String,
    pub target: String,
    pub strategy: SearchStrategy,
    pub mode: SearchMode,
    pub budget: u32,
    pub max_results: u32,
}

#[derive(Debug)]
pub struct BabelSearchConfig {
    pub prompt: String,
    pub target: String,
    pub strategy: BabelSearchStrategy,
    pub mode: SearchMode,
    pub budget: u32,
    pub max_results: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchConfigError {
    TargetLength,
    Budget,
    ResultLimit,
}

impl fmt::Display for SearchConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetLength => write!(
                formatter,
                "Target must contain 1 to {MAX_TARGET_BYTES} UTF-8 bytes."
            ),
            Self::Budget => formatter.write_str("Search budget must be positive."),
            Self::ResultLimit => write!(formatter, "Result limit must be from 1 to {MAX_RESULTS}."),
        }
    }
}

impl std::error::Error for SearchConfigError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BabelSearchConfigError {
    Common(SearchConfigError),
    ResultLimit,
}

impl fmt::Display for BabelSearchConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Common(error) => error.fmt(formatter),
            Self::ResultLimit => write!(
                formatter,
                "Babel result limit must be from 1 to {MAX_BABEL_RESULTS}."
            ),
        }
    }
}

impl std::error::Error for BabelSearchConfigError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchStatus {
    Running,
    Paused,
    Completed,
    Exhausted,
    Stopped,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SearchProgress {
    pub status: SearchStatus,
    pub checked: u32,
    pub remaining: u32,
    pub exact_matches: u32,
    pub best_score: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SearchResult {
    pub address: String,
    pub weight_hash: String,
    pub position: u32,
    pub generated_bytes: Vec<u8>,
    pub exact_match: bool,
    pub total_log_probability: Option<f64>,
    pub mean_log_probability: Option<f64>,
    pub duration_ms: f64,
}

enum CandidatePhase {
    Compare(usize),
    Retain,
}

struct Candidate {
    phase: CandidatePhase,
    duration_ms: f64,
    exact_match: bool,
    total_log_probability: f64,
}

enum CandidateSource {
    V1 {
        strategy: SearchStrategy,
        mind: Option<Mind>,
    },
    Babel {
        seed: Option<u64>,
        address: BabelAddress,
        weights: Option<Weights>,
    },
}

impl CandidateSource {
    fn prepare(&mut self, checked: u32) {
        match self {
            Self::V1 { strategy, mind } => {
                let address = strategy
                    .address_at(checked + 1)
                    .expect("a running search has an unchecked address");
                if let Some(mind) = mind {
                    mind.regenerate(address);
                } else {
                    *mind = Some(create_model(address));
                }
            }
            Self::Babel {
                seed,
                address,
                weights,
            } => {
                if let Some(seed) = seed {
                    address.fill_seeded(*seed, checked);
                } else if checked > 0 {
                    let advanced = address.increment();
                    debug_assert!(advanced, "a running sequential search cannot wrap");
                }
                if let Some(weights) = weights {
                    address.decode_into(weights);
                } else {
                    *weights = Some(address.decode());
                }
            }
        }
    }

    fn weights(&self) -> &Weights {
        match self {
            Self::V1 { mind, .. } => mind.as_ref().map(|mind| &mind.weights),
            Self::Babel { weights, .. } => weights.as_ref(),
        }
        .expect("an active candidate has weights")
    }

    fn identity(&self) -> (String, String, Option<BabelAddress>) {
        match self {
            Self::V1 { mind, .. } => {
                let mind = mind.as_ref().expect("an active candidate has a mind");
                (
                    mind.address().to_string(),
                    mind.hash_weights().to_owned(),
                    None,
                )
            }
            Self::Babel { address, .. } => (
                address.model_id(),
                self.weights().hash_weights(),
                Some(address.clone()),
            ),
        }
    }

    fn exhausted(&self, checked: u32) -> bool {
        match self {
            Self::V1 { strategy, .. } => strategy.address_at(checked + 1).is_none(),
            Self::Babel { seed, address, .. } => seed.is_none() && address.is_max(),
        }
    }
}

pub struct SearchSession {
    prompt: String,
    target: String,
    mode: SearchMode,
    budget: u32,
    max_results: usize,
    status: SearchStatus,
    checked: u32,
    exact_matches: u32,
    results: Vec<SearchResult>,
    result_addresses: Vec<BabelAddress>,
    candidate: Option<Candidate>,
    source: Option<CandidateSource>,
    context: DecodeContext,
    generated: Vec<u8>,
}

impl SearchSession {
    pub fn new(config: SearchConfig) -> Result<Self, SearchConfigError> {
        validate_config(
            &config.target,
            config.budget,
            config.max_results,
            MAX_RESULTS,
        )?;
        Ok(Self::configured(
            config.prompt,
            config.target,
            config.mode,
            config.budget,
            config.max_results,
            CandidateSource::V1 {
                strategy: config.strategy,
                mind: None,
            },
        ))
    }

    pub fn new_babel(config: BabelSearchConfig) -> Result<Self, BabelSearchConfigError> {
        validate_config(
            &config.target,
            config.budget,
            config.max_results,
            MAX_BABEL_RESULTS,
        )
        .map_err(|error| match error {
            SearchConfigError::ResultLimit => BabelSearchConfigError::ResultLimit,
            other => BabelSearchConfigError::Common(other),
        })?;
        let (seed, address) = match config.strategy {
            BabelSearchStrategy::Random { seed } => (Some(seed), BabelAddress::zero()),
            BabelSearchStrategy::Sequential { start } => (None, start),
        };
        Ok(Self::configured(
            config.prompt,
            config.target,
            config.mode,
            config.budget,
            config.max_results,
            CandidateSource::Babel {
                seed,
                address,
                weights: None,
            },
        ))
    }

    fn configured(
        prompt: String,
        target: String,
        mode: SearchMode,
        budget: u32,
        max_results: u32,
        source: CandidateSource,
    ) -> Self {
        let generated = Vec::with_capacity(target.len());
        Self {
            prompt,
            target,
            mode,
            budget,
            max_results: max_results as usize,
            status: SearchStatus::Running,
            checked: 0,
            exact_matches: 0,
            results: Vec::new(),
            result_addresses: Vec::new(),
            candidate: None,
            source: Some(source),
            context: DecodeContext::new(),
            generated,
        }
    }

    /// Advance up to 16 units per call. Each unit initializes one mind,
    /// evaluates at most one context window, or hashes one retained mind.
    /// Supply a monotonic millisecond clock to measure active candidate time.
    pub fn step(&mut self, units: u32, mut now: impl FnMut() -> f64) {
        for _ in 0..units.min(MAX_WORK_UNITS) {
            if self.status != SearchStatus::Running {
                break;
            }
            self.advance(&mut now);
        }
    }

    pub fn progress(&self) -> SearchProgress {
        SearchProgress {
            status: self.status,
            checked: self.checked,
            remaining: self.budget - self.checked,
            exact_matches: self.exact_matches,
            best_score: self
                .results
                .first()
                .and_then(|result| result.mean_log_probability),
        }
    }

    pub fn results(&self) -> &[SearchResult] {
        &self.results
    }

    /// Fetch a retained Babel result's raw address by one-based run position.
    pub fn result_address(&self, position: u32) -> Option<&BabelAddress> {
        let index = self
            .results
            .iter()
            .position(|result| result.position == position)?;
        self.result_addresses.get(index)
    }

    pub fn pause(&mut self) {
        if self.status == SearchStatus::Running {
            self.status = SearchStatus::Paused;
        }
    }

    pub fn resume(&mut self) {
        if self.status == SearchStatus::Paused {
            self.status = SearchStatus::Running;
        }
    }

    pub fn cancel(&mut self) {
        if matches!(self.status, SearchStatus::Running | SearchStatus::Paused) {
            self.status = SearchStatus::Stopped;
            self.candidate = None;
            self.source = None;
        }
    }

    fn advance(&mut self, now: &mut impl FnMut() -> f64) {
        let started = now();
        let source = self
            .source
            .as_mut()
            .expect("a running search has a candidate source");
        let Some(mut candidate) = self.candidate.take() else {
            source.prepare(self.checked);
            self.context.start(&self.prompt);
            self.generated.clear();
            self.candidate = Some(Candidate {
                phase: CandidatePhase::Compare(0),
                duration_ms: (now() - started).max(0.0),
                exact_match: true,
                total_log_probability: 0.0,
            });
            return;
        };

        let target = self.target.as_bytes();
        let weights = source.weights();
        match &mut candidate.phase {
            CandidatePhase::Compare(offset) => {
                let byte = target[*offset];
                let logits = self.context.logits(weights);
                let next_byte = match self.mode {
                    SearchMode::Exact => {
                        let emitted = greedy(&logits, 0..=u8::MAX);
                        if emitted != byte {
                            self.record_checked(false);
                            return;
                        }
                        self.generated.push(emitted);
                        emitted
                    }
                    SearchMode::Probability => {
                        candidate.exact_match =
                            candidate.exact_match && byte == greedy(&logits, 0..=u8::MAX);
                        candidate.total_log_probability += log_probability(&logits, byte);
                        byte
                    }
                };

                *offset += 1;
                if *offset < target.len() {
                    self.context.push(next_byte);
                } else if self.should_retain(&candidate) {
                    if self.mode == SearchMode::Probability {
                        self.context.start(&self.prompt);
                    }
                    candidate.phase = CandidatePhase::Retain;
                } else {
                    self.record_checked(candidate.exact_match);
                    return;
                }
            }
            CandidatePhase::Retain if self.generated.len() < target.len() => {
                let byte = greedy(&self.context.logits(weights), 0..=u8::MAX);
                self.generated.push(byte);
                self.context.push(byte);
            }
            CandidatePhase::Retain => {
                let (address, weight_hash, raw_address) = source.identity();
                let total = (self.mode == SearchMode::Probability)
                    .then_some(candidate.total_log_probability);
                let result = SearchResult {
                    address,
                    weight_hash,
                    position: self.checked + 1,
                    generated_bytes: self.generated.clone(),
                    exact_match: candidate.exact_match,
                    total_log_probability: total,
                    mean_log_probability: total.map(|value| value / target.len() as f64),
                    duration_ms: candidate.duration_ms + (now() - started).max(0.0),
                };
                self.insert_result(result, raw_address);
                self.record_checked(candidate.exact_match);
                return;
            }
        }
        candidate.duration_ms += (now() - started).max(0.0);
        self.candidate = Some(candidate);
    }

    fn should_retain(&self, candidate: &Candidate) -> bool {
        self.results.len() < self.max_results
            || self
                .results
                .last()
                .and_then(|result| result.total_log_probability)
                .is_some_and(|last| candidate.total_log_probability > last)
    }

    fn insert_result(&mut self, result: SearchResult, address: Option<BabelAddress>) {
        let index = self
            .results
            .partition_point(|entry| entry.total_log_probability >= result.total_log_probability);
        if self.results.len() == self.max_results {
            self.results.pop();
            self.result_addresses.pop();
        }
        if let Some(address) = address {
            self.result_addresses.insert(index, address);
        }
        self.results.insert(index, result);
    }

    fn record_checked(&mut self, exact_match: bool) {
        self.checked += 1;
        self.exact_matches += u32::from(exact_match);
        self.status = if self.checked == self.budget {
            SearchStatus::Completed
        } else if self
            .source
            .as_ref()
            .is_some_and(|source| source.exhausted(self.checked))
        {
            SearchStatus::Exhausted
        } else {
            return;
        };
        self.source = None;
    }
}

fn validate_config(
    target: &str,
    budget: u32,
    max_results: u32,
    cap: u32,
) -> Result<(), SearchConfigError> {
    if !(1..=MAX_TARGET_BYTES).contains(&target.len()) {
        return Err(SearchConfigError::TargetLength);
    }
    if budget == 0 {
        return Err(SearchConfigError::Budget);
    }
    if !(1..=cap).contains(&max_results) {
        return Err(SearchConfigError::ResultLimit);
    }
    Ok(())
}

/// Sum the target byte log probabilities by feeding each true byte back as context.
pub fn score_target(mind: &Mind, prompt: &str, target: &[u8]) -> f64 {
    score_weights(&mind.weights, prompt, target)
}

/// Sum the target byte log probabilities for a decoded Babel mind.
pub fn score_babel_target(mind: &BabelMind, prompt: &str, target: &[u8]) -> f64 {
    score_weights(&mind.weights, prompt, target)
}

fn score_weights(weights: &Weights, prompt: &str, target: &[u8]) -> f64 {
    let mut context = DecodeContext::new();
    context.start(prompt);
    let mut total = 0.0;
    for &byte in target {
        total += log_probability(&context.logits(weights), byte);
        context.push(byte);
    }
    total
}

pub(crate) fn log_probability(logits: &[f32; VOCAB_SIZE], byte: u8) -> f64 {
    let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum = logits
        .iter()
        .map(|&logit| libm::exp(f64::from(logit) - max))
        .sum();
    (f64::from(logits[usize::from(byte)]) - max) - libm::log(sum)
}
