//! Resumable search over deterministic v1 minds.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::inference::DecodeContext;
use crate::tokenizer::greedy;
use crate::{Mind, VOCAB_SIZE, create_model};

pub const RANDOM_SAMPLER_VERSION: &str = "splitmix64-permutation-v1";
pub const SEQUENTIAL_SAMPLER_VERSION: &str = "sequential-u64-v1";
pub const MAX_TARGET_BYTES: usize = 1024;
pub const MAX_RESULTS: u32 = 1000;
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
                let mut value = seed.wrapping_add(0x9e3779b97f4a7c15_u64.wrapping_mul(offset + 1));
                value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
                Some(value ^ (value >> 31))
            }
            Self::Sequential { start } => start.checked_add(offset),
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

pub struct SearchSession {
    config: SearchConfig,
    status: SearchStatus,
    checked: u32,
    exact_matches: u32,
    results: Vec<SearchResult>,
    candidate: Option<Candidate>,
    mind: Option<Mind>,
    context: DecodeContext,
    generated: Vec<u8>,
}

impl SearchSession {
    pub fn new(config: SearchConfig) -> Result<Self, SearchConfigError> {
        if !(1..=MAX_TARGET_BYTES).contains(&config.target.len()) {
            return Err(SearchConfigError::TargetLength);
        }
        if config.budget == 0 {
            return Err(SearchConfigError::Budget);
        }
        if !(1..=MAX_RESULTS).contains(&config.max_results) {
            return Err(SearchConfigError::ResultLimit);
        }
        let generated = Vec::with_capacity(config.target.len());
        Ok(Self {
            config,
            status: SearchStatus::Running,
            checked: 0,
            exact_matches: 0,
            results: Vec::new(),
            candidate: None,
            mind: None,
            context: DecodeContext::new(),
            generated,
        })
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
            remaining: self.config.budget - self.checked,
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
            self.mind = None;
        }
    }

    fn advance(&mut self, now: &mut impl FnMut() -> f64) {
        let started = now();
        let Some(mut candidate) = self.candidate.take() else {
            let address = self
                .config
                .strategy
                .address_at(self.checked + 1)
                .expect("a running search has an unchecked address");
            if let Some(mind) = &mut self.mind {
                mind.regenerate(address);
            } else {
                self.mind = Some(create_model(address));
            }
            self.context.start(&self.config.prompt);
            self.generated.clear();
            self.candidate = Some(Candidate {
                phase: CandidatePhase::Compare(0),
                duration_ms: (now() - started).max(0.0),
                exact_match: true,
                total_log_probability: 0.0,
            });
            return;
        };

        let target = self.config.target.as_bytes();
        let mind = self.mind.as_ref().expect("an active candidate has a mind");
        match &mut candidate.phase {
            CandidatePhase::Compare(offset) => {
                let byte = target[*offset];
                let logits = self.context.logits(mind);
                let next_byte = match self.config.mode {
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
                    if self.config.mode == SearchMode::Probability {
                        self.context.start(&self.config.prompt);
                    }
                    candidate.phase = CandidatePhase::Retain;
                } else {
                    self.record_checked(candidate.exact_match);
                    return;
                }
            }
            CandidatePhase::Retain if self.generated.len() < target.len() => {
                let byte = greedy(&self.context.logits(mind), 0..=u8::MAX);
                self.generated.push(byte);
                self.context.push(byte);
            }
            CandidatePhase::Retain => {
                let weight_hash = mind.hash_weights().to_owned();
                let total = (self.config.mode == SearchMode::Probability)
                    .then_some(candidate.total_log_probability);
                let result = SearchResult {
                    address: mind.address().to_string(),
                    weight_hash,
                    position: self.checked + 1,
                    generated_bytes: self.generated.clone(),
                    exact_match: candidate.exact_match,
                    total_log_probability: total,
                    mean_log_probability: total.map(|value| value / target.len() as f64),
                    duration_ms: candidate.duration_ms + (now() - started).max(0.0),
                };
                self.insert_result(result);
                self.record_checked(candidate.exact_match);
                return;
            }
        }
        candidate.duration_ms += (now() - started).max(0.0);
        self.candidate = Some(candidate);
    }

    fn should_retain(&self, candidate: &Candidate) -> bool {
        self.results.len() < self.config.max_results as usize
            || self
                .results
                .last()
                .and_then(|result| result.total_log_probability)
                .is_some_and(|last| candidate.total_log_probability > last)
    }

    fn insert_result(&mut self, result: SearchResult) {
        let index = self
            .results
            .partition_point(|entry| entry.total_log_probability >= result.total_log_probability);
        if self.results.len() == self.config.max_results as usize {
            self.results.pop();
        }
        self.results.insert(index, result);
    }

    fn record_checked(&mut self, exact_match: bool) {
        self.checked += 1;
        self.exact_matches += u32::from(exact_match);
        self.status = if self.checked == self.config.budget {
            SearchStatus::Completed
        } else if self.config.strategy.address_at(self.checked + 1).is_none() {
            SearchStatus::Exhausted
        } else {
            return;
        };
        self.mind = None;
    }
}

/// Sum the target byte log probabilities by feeding each true byte back as context.
pub fn score_target(mind: &Mind, prompt: &str, target: &[u8]) -> f64 {
    let mut context = DecodeContext::new();
    context.start(prompt);
    let mut total = 0.0;
    for &byte in target {
        total += log_probability(&context.logits(mind), byte);
        context.push(byte);
    }
    total
}

fn log_probability(logits: &[f32; VOCAB_SIZE], byte: u8) -> f64 {
    let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum = logits
        .iter()
        .map(|&logit| libm::exp(f64::from(logit) - max))
        .sum();
    (f64::from(logits[usize::from(byte)]) - max) - libm::log(sum)
}
