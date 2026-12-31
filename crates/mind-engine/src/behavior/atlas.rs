use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::babel::{ADDRESS_BYTES, ADDRESS_VERSION, BabelAddress};
use crate::benchmark::{MAX_ROUNDS, Split};
use crate::guided::answer_metrics::{Sensitivity, VERSION as ANSWER_VERSION};
use crate::guided::frozen_core::{
    ATLAS_DATASET_VERSION, Assessment, BANK_COUNT, Bank, Benchmark, Condition, Controls, Report,
    Suite,
};
use crate::research_weights::Distribution;
use serde::{Deserialize, Serialize};

use super::profile::{Profile, VERSION as PROFILE_VERSION};

pub const SIDE: usize = 10;
pub const CELLS: usize = SIDE * SIDE;
pub const ARCHIVE_VERSION: &str = "behavioral-atlas-v1";
pub const QUALITY_VERSION: &str = "actual-then-log-target-v1";
pub const MAX_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;
const EDGES: [f64; SIDE - 1] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

pub fn cell_index(diversity: f64, correct_reactions: f64) -> Result<usize, String> {
    let bin = |value| EDGES.partition_point(|&edge| value >= edge);
    if !(0.0..=1.0).contains(&diversity) || !(0.0..=1.0).contains(&correct_reactions) {
        return Err("Both behavioral descriptors must be within [0, 1].".into());
    }
    Ok(bin(correct_reactions) * SIDE + bin(diversity))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Group {
    UniformRandom,
    SeededRandom,
    ArchitectureAware,
    SparseRandom,
    Evolved,
    FrozenCore,
    OutputOnly,
    TrainedReference,
    MapElites,
    RandomSearch,
    StandardEvolution,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits {
    pub memory_mib: usize,
    pub archive_mib: usize,
    pub lineage_events: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            memory_mib: 32,
            archive_mib: 32,
            lineage_events: 256,
        }
    }
}

impl Limits {
    pub(super) fn check(
        self,
        budget: u32,
        prompts: usize,
        population: usize,
    ) -> Result<(), String> {
        if !(4..=128).contains(&self.memory_mib)
            || !(1..=64).contains(&self.archive_mib)
            || self.lineage_events > 4096
            || budget > 1_000_000
            || (budget as usize) < prompts
        {
            return Err("Invalid logit, memory, archive or lineage limit.".into());
        }
        let candidates = budget as usize / prompts;
        let models = candidates.min(CELLS + population);
        let archive_bound = 32_768
            + models * (2 * ADDRESS_BYTES + 16_384 + 4 * prompts)
            + candidates * 72
            + candidates.min(self.lineage_events) * 768;
        if archive_bound > self.archive_mib * 1024 * 1024 {
            return Err("Archive limit is too small for this budget and population.".into());
        }
        if self.accounted_bytes(prompts, models, candidates) > self.memory_mib * 1024 * 1024 {
            return Err("Working memory limit is too small for this budget and population.".into());
        }
        Ok(())
    }

    pub(super) fn accounted_bytes(self, prompts: usize, models: usize, candidates: usize) -> usize {
        // Reserve bounded inference scratch space, profile/weight storage, and the identity index.
        3 * 1024 * 1024
            + prompts * 8192
            + models * (ADDRESS_BYTES + 8192 + 2 * prompts)
            + candidates * 128
            + candidates.min(self.lineage_events) * 768
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quality {
    pub primary: f64,
    pub mean_target_log_probability: f64,
}

impl Quality {
    pub fn from_profile(profile: &Profile) -> Self {
        Self {
            primary: profile.primary(),
            mean_target_log_probability: profile.mean_target_log_probability,
        }
    }

    pub fn compare(self, other: Self) -> Ordering {
        self.primary.total_cmp(&other.primary).then_with(|| {
            self.mean_target_log_probability
                .total_cmp(&other.mean_target_log_probability)
        })
    }

    pub(super) fn rank(self, id: &str, other: Self, other_id: &str) -> Ordering {
        self.compare(other).then_with(|| other_id.cmp(id))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Origin {
    Root,
    Sample {
        distribution: Distribution,
        seed: u32,
    },
    Mutation {
        parent_id: String,
        seed: u32,
    },
    Imported {
        source: String,
        name: String,
    },
}

impl Origin {
    pub(super) fn valid(&self) -> bool {
        match self {
            Self::Imported { source, name } => {
                !source.is_empty() && source.len() <= 160 && !name.is_empty() && name.len() <= 160
            }
            Self::Mutation { parent_id, .. } => valid_id(parent_id),
            _ => true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestResult {
    pub condition: Condition,
    pub raw_exact: f64,
    pub pair_exact: Option<f64>,
    pub primary_interval: [f64; 2],
    pub controls: Controls,
    pub matched_base: Option<Sensitivity>,
}

impl From<&Report> for TestResult {
    fn from(report: &Report) -> Self {
        Self {
            condition: report.suite.condition,
            raw_exact: report.profile.exact_rate,
            pair_exact: report.metrics.pair_exact,
            primary_interval: report.primary_interval,
            controls: report.controls.clone(),
            matched_base: report.matched_base.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Independent {
    pub seed: u32,
    pub rounds: u32,
    pub comparisons: u32,
    pub validation: TestResult,
    pub held_out: Vec<TestResult>,
}

impl From<&Assessment> for Independent {
    fn from(assessment: &Assessment) -> Self {
        Self {
            seed: assessment.seed,
            rounds: assessment.rounds,
            comparisons: assessment.comparisons,
            validation: TestResult::from(&assessment.validation),
            held_out: assessment.held_out.iter().map(TestResult::from).collect(),
        }
    }
}

impl Independent {
    pub(super) fn check(&self, benchmark: Benchmark) -> Result<(), String> {
        let valid_bank = |result: &TestResult, condition| {
            let pair = benchmark == Benchmark::Retrieval;
            let primary = result.pair_exact.unwrap_or(result.raw_exact);
            let radius = libm::sqrt(
                libm::log(2.0 * f64::from(self.comparisons) / 0.05)
                    / (2.0 * f64::from(self.rounds)),
            );
            let [lower, upper] = result.primary_interval;
            result.condition == condition
                && result.pair_exact.is_some() == pair
                && (0.0..=1.0).contains(&result.raw_exact)
                && (0.0..=1.0).contains(&primary)
                && (lower - (primary - radius).max(0.0)).abs() <= 1e-12
                && (upper - (primary + radius).min(1.0)).abs() <= 1e-12
                && [
                    &result.controls.constant,
                    &result.controls.random,
                    &result.controls.position,
                ]
                .into_iter()
                .chain(result.controls.first_value.as_ref())
                .all(|control| {
                    (0.0..=1.0).contains(&control.exact)
                        && control.pair_exact.is_some() == pair
                        && control
                            .pair_exact
                            .is_none_or(|value| (0.0..=1.0).contains(&value))
                })
        };
        if !(2..=MAX_ROUNDS).contains(&self.rounds)
            || self.comparisons < BANK_COUNT
            || self.held_out.len() != Condition::HELD_OUT.len()
            || !valid_bank(&self.validation, Condition::Base)
            || !self
                .held_out
                .iter()
                .zip(Condition::HELD_OUT)
                .all(|(bank, condition)| valid_bank(bank, condition))
        {
            return Err("Invalid independent benchmark results in the archive.".into());
        }
        Ok(())
    }

    pub fn validated(&self) -> bool {
        self.held_out.len() == Condition::HELD_OUT.len()
            && self
                .held_out
                .iter()
                .zip(Condition::HELD_OUT)
                .all(|(result, condition)| {
                    let score = |control: &crate::guided::frozen_core::Control| {
                        control.pair_exact.unwrap_or(control.exact)
                    };
                    let expected_random: f64 = if result.pair_exact.is_some() {
                        0.0625
                    } else {
                        0.25
                    };
                    let baseline = expected_random
                        .max(score(&result.controls.random))
                        .max(score(&result.controls.constant));
                    result.condition == condition && result.primary_interval[0] > baseline
                })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    #[serde(with = "hex_address")]
    pub address: BabelAddress,
    pub profile: Profile,
    pub origin: Origin,
    pub ordinal: u32,
    pub independent: Option<Independent>,
}

mod hex_address {
    use crate::babel::BabelAddress;
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(
        value: &BabelAddress,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_hex())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BabelAddress, D::Error> {
        let hex = String::deserialize(deserializer)?;
        BabelAddress::from_hex(&hex).map_err(D::Error::custom)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub elite_id: String,
    pub count: u32,
    pub first_logit: u32,
    pub improvements: u32,
    pub tie_replacements: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    pub candidates: u32,
    pub logical_calls: u32,
    pub transformer_calls: u32,
    pub readouts: u32,
    pub prompt_bytes: u64,
    pub duplicate_profiles_reused: u32,
    pub duration_micros: u64,
    pub accounted_peak_bytes: usize,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Stats {
    pub occupied: usize,
    pub coverage: f64,
    pub qd_score: f64,
    pub mean_elite_quality: Option<f64>,
    pub best_quality: Option<f64>,
    pub elite_qualities: Vec<f64>,
    pub improved_cells: usize,
    pub improvements: u32,
    pub unique_addresses: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Atlas {
    pub archive_version: String,
    pub profile_version: String,
    pub quality_version: String,
    pub benchmark_version: String,
    pub answer_metrics_version: String,
    pub address_version: String,
    pub bin_edges: [f64; SIDE - 1],
    pub group: Group,
    pub title: String,
    pub suite: Suite,
    pub logit_budget: u32,
    pub limits: Limits,
    pub work: Work,
    pub cells: BTreeMap<usize, Cell>,
    pub(super) models: BTreeMap<String, Model>,
    pub(super) seen: BTreeSet<String>,
}

impl Atlas {
    pub(super) fn new(
        suite: Suite,
        group: Group,
        title: String,
        budget: u32,
        limits: Limits,
    ) -> Self {
        Self {
            archive_version: ARCHIVE_VERSION.into(),
            profile_version: PROFILE_VERSION.into(),
            quality_version: QUALITY_VERSION.into(),
            benchmark_version: ATLAS_DATASET_VERSION.into(),
            answer_metrics_version: ANSWER_VERSION.into(),
            address_version: ADDRESS_VERSION.into(),
            bin_edges: EDGES,
            group,
            title,
            suite,
            logit_budget: budget,
            limits,
            work: Work::default(),
            cells: BTreeMap::new(),
            models: BTreeMap::new(),
            seen: BTreeSet::new(),
        }
    }

    pub fn has_budget(&self) -> bool {
        self.work.logical_calls + self.suite.rounds * self.suite.benchmark.prompts_per_round()
            <= self.logit_budget
    }

    pub fn model(&self, id: &str) -> Option<&Model> {
        self.models.get(id)
    }

    pub fn stats(&self) -> Stats {
        let qualities: Vec<_> = self
            .cells
            .values()
            .map(|cell| self.models[&cell.elite_id].profile.primary())
            .collect();
        let occupied = qualities.len();
        let qd_score = qualities.iter().sum::<f64>();
        Stats {
            occupied,
            coverage: occupied as f64 / CELLS as f64,
            qd_score,
            mean_elite_quality: (occupied != 0).then(|| qd_score / occupied as f64),
            best_quality: qualities.iter().copied().reduce(f64::max),
            elite_qualities: qualities,
            improved_cells: self
                .cells
                .values()
                .filter(|cell| cell.improvements > 0)
                .count(),
            improvements: self.cells.values().map(|cell| cell.improvements).sum(),
            unique_addresses: self.seen.len(),
        }
    }

    pub(super) fn place(&mut self, id: &str) -> Option<String> {
        let profile = &self.models[id].profile;
        let key = cell_index(profile.output_diversity, profile.correct_reaction_rate).unwrap();
        let slot = self.cells.entry(key).or_insert_with(|| Cell {
            elite_id: id.into(),
            count: 0,
            first_logit: self.work.logical_calls,
            improvements: 0,
            tie_replacements: 0,
        });
        slot.count += 1;
        let new_score = Quality::from_profile(profile);
        let old_score = Quality::from_profile(&self.models[&slot.elite_id].profile);
        if new_score.rank(id, old_score, &slot.elite_id).is_gt() {
            if new_score.compare(old_score).is_gt() {
                slot.improvements += 1;
            } else {
                slot.tie_replacements += 1;
            }
            return Some(std::mem::replace(&mut slot.elite_id, id.into()));
        }
        None
    }

    pub(super) fn validate(&self, bank: &Bank) -> Result<(), String> {
        let work = &self.work;
        let prompts = bank.tasks.len() as u32;
        let call_budget = u64::from(prompts) * u64::from(work.candidates);
        if self.archive_version != ARCHIVE_VERSION
            || self.profile_version != PROFILE_VERSION
            || self.quality_version != QUALITY_VERSION
            || self.benchmark_version != ATLAS_DATASET_VERSION
            || self.answer_metrics_version != ANSWER_VERSION
            || self.address_version != ADDRESS_VERSION
            || self.bin_edges != EDGES
            || self.suite.split != Split::Discovery
            || self.title.is_empty()
            || self.title.len() > 160
            || call_budget != u64::from(work.logical_calls)
            || work.logical_calls > self.logit_budget
            || work.readouts > work.logical_calls
            || work.transformer_calls > work.readouts
            || work.duplicate_profiles_reused > work.candidates
            || u64::from(work.readouts)
                != u64::from(prompts)
                    * u64::from(
                        work.candidates
                            .saturating_sub(work.duplicate_profiles_reused),
                    )
            || self.cells.len() > CELLS
            || self.seen.len() < self.models.len()
            || self.seen.len() > work.candidates as usize
            || self.seen.iter().any(|id| !valid_id(id))
            || self.cells.values().map(|c| u64::from(c.count)).sum::<u64>()
                != u64::from(work.candidates)
        {
            return Err("Unsupported or inconsistent atlas archive.".into());
        }
        for (id, model) in &self.models {
            let profile = &model.profile;
            let unit = |v| (0.0..=1.0).contains(&v);
            let retrieval = self.suite.benchmark == Benchmark::Retrieval;
            if model.address.model_id() != *id
                || !self.seen.contains(id)
                || !model.origin.valid()
                || model.ordinal == 0
                || model.ordinal > work.candidates
                || profile.outputs.len() != prompts as usize
                || profile.pair_exact.is_some() != retrieval
                || !unit(profile.primary())
                || !unit(profile.raw_exact)
                || !unit(profile.weight_sparsity)
                || profile.mean_target_log_probability > 0.0
                || cell_index(profile.output_diversity, profile.correct_reaction_rate).is_err()
            {
                return Err("Invalid model, provenance or profile in the atlas archive.".into());
            }
            if let Some(result) = &model.independent {
                result.check(self.suite.benchmark)?;
            }
        }
        for (&key, cell) in &self.cells {
            let model = self
                .models
                .get(&cell.elite_id)
                .ok_or("Atlas is missing an elite address.")?;
            if key
                != cell_index(
                    model.profile.output_diversity,
                    model.profile.correct_reaction_rate,
                )?
                || cell.count == 0
                || u64::from(cell.improvements) + u64::from(cell.tie_replacements)
                    >= u64::from(cell.count)
                || cell.first_logit == 0
                || cell.first_logit > work.logical_calls
                || !cell.first_logit.is_multiple_of(prompts)
            {
                return Err("Invalid cell or elite coordinates in the atlas archive.".into());
            }
        }
        Ok(())
    }
}

pub(super) fn valid_id(id: &str) -> bool {
    id.len() == 64
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
