use super::{Config, ENGINE_VERSION, Generation, MAX_ARCHIVE_BYTES, Session, Work};
use crate::babel::{self, BabelAddress, BabelMind};
use crate::benchmark::{
    BENCHMARK_VERSION, GENERATOR_VERSION, Profile, Split, confirmed, evaluate, tasks, v2,
};
use crate::research_weights::{
    Change, DISTRIBUTION_VERSION, Distribution, MUTATION_VERSION, generate, mutate,
};
use crate::{
    BLOCKS, CONTEXT_LENGTH, EMBEDDING_DIM, FEEDFORWARD_DIM, HEADS, PARAMETER_COUNT, VOCAB_SIZE,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Origin {
    Sample {
        distribution: Distribution,
        seed: u32,
    },
    Supplied {
        slot: usize,
    },
    Mutation {
        parent: usize,
        seed: u32,
        changes: Vec<Change>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        adaptive: Option<AdaptiveEdit>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveEdit {
    pub operator: usize,
    pub mutation: crate::research_weights::MutationConfig,
}

impl Origin {
    pub fn change_count(&self) -> usize {
        match self {
            Self::Mutation { changes, .. } => changes.len(),
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Score {
    pub mean_log_probability: f64,
    pub exact_rate: f64,
    pub byte_match_rate: f64,
    pub repetition_rate: f64,
    pub mean_output_entropy: f64,
    pub constant_exact_rate: f64,
    pub random_exact_rate: f64,
    pub shuffled_exact_rate: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitness: Option<f64>,
}

impl From<&Profile> for Score {
    fn from(p: &Profile) -> Self {
        Self {
            mean_log_probability: p.mean_log_probability,
            exact_rate: p.exact_rate,
            byte_match_rate: p.byte_match_rate,
            repetition_rate: p.repetition_rate,
            mean_output_entropy: p.mean_output_entropy,
            constant_exact_rate: p.constant_exact_rate,
            random_exact_rate: p.random_exact_rate,
            shuffled_exact_rate: p.shuffled_exact_rate,
            fitness: None,
        }
    }
}

impl Score {
    pub fn value(&self) -> f64 {
        self.fitness.unwrap_or(self.mean_log_probability)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub generation: u32,
    pub root: usize,
    pub origin: Origin,
    pub score: Score,
}

impl Record {
    pub(super) fn rank(&self, other: &Self) -> Ordering {
        other
            .score
            .value()
            .total_cmp(&self.score.value())
            .then_with(|| self.id.cmp(&other.id))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Assessment {
    #[serde(default)]
    pub exploratory: bool,
    #[serde(default)]
    pub benchmark_seed: Option<u32>,
    pub validation: Profile,
    pub held_out: Profile,
    pub finalists: u32,
    pub confirmed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Archive {
    pub format: String,
    pub engine_version: String,
    pub benchmark_version: String,
    pub generator_version: String,
    pub address_version: String,
    pub mutation_version: String,
    pub sampler_version: String,
    pub architecture: [usize; 7],
    pub selection: String,
    pub runtime: String,
    pub config: Config,
    pub supplied_hex: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_lineages: Vec<super::StartingLineage>,
    pub records: Vec<Record>,
    pub history: Vec<Generation>,
    pub work: Work,
    pub stop_reason: String,
    pub winner: Option<usize>,
    pub winner_hex: Option<String>,
    pub discovery: Option<Profile>,
    pub assessment: Option<Assessment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guided_assessment: Option<GuidedAssessment>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuidedAssessment {
    pub seed: u32,
    pub rounds: u32,
    pub comparisons: u32,
    pub exploratory: bool,
    pub results: Vec<v2::ResultV2>,
}

const GUIDED_FORMAT: &str = "library-of-minds-guided-experiment-v2";
const FORMAT: &str = "library-of-minds-experiment-v1";
const SELECTION: &str = "discovery-mean-target-logp-desc-model-id-asc-v1";
const ARCH: [usize; 7] = [
    PARAMETER_COUNT,
    CONTEXT_LENGTH,
    VOCAB_SIZE,
    BLOCKS,
    HEADS,
    EMBEDDING_DIM,
    FEEDFORWARD_DIM,
];

fn versions(config: &Config) -> [&'static str; 6] {
    if config.guided.is_some() {
        [
            GUIDED_FORMAT,
            "guided-research-engine-v2",
            v2::VERSION,
            v2::GENERATOR,
            crate::guided::adaptive_mutation::VERSION,
            crate::guided::FITNESS_VERSION,
        ]
    } else {
        [
            FORMAT,
            ENGINE_VERSION,
            BENCHMARK_VERSION,
            GENERATOR_VERSION,
            MUTATION_VERSION,
            SELECTION,
        ]
    }
}

impl Session {
    /// Consume the search so no held-out result can ever flow back into selection.
    pub fn finish(mut self, runtime: String) -> Result<Archive, String> {
        if self.slot > 0 && self.work.inference_calls > self.history.last().map_or(0, |g| g.calls) {
            self.record_generation();
        }
        let reason = self
            .reason
            .ok_or("Freeze the search before testing a finalist.")?;
        let [format, engine, benchmark, generator, mutation, selection] = versions(&self.config);
        Ok(Archive {
            format: format.into(),
            engine_version: engine.into(),
            benchmark_version: benchmark.into(),
            generator_version: generator.into(),
            address_version: babel::ADDRESS_VERSION.into(),
            mutation_version: mutation.into(),
            sampler_version: DISTRIBUTION_VERSION.into(),
            architecture: ARCH,
            selection: selection.into(),
            runtime,
            config: self.config,
            input_lineages: self.input_lineages,
            supplied_hex: self.starts.iter().map(BabelAddress::to_hex).collect(),
            records: self.records,
            history: self.history,
            work: self.work,
            stop_reason: reason,
            winner: self.best.as_ref().map(|c| c.index),
            winner_hex: self.best.map(|c| c.address.to_hex()),
            discovery: self.best_profile,
            assessment: None,
            guided_assessment: None,
        })
    }
}

impl Archive {
    pub fn from_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_ARCHIVE_BYTES {
            return Err("Experiment archive exceeds 64 MiB.".into());
        }
        let mut archive: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        // Early v1 assessments always used the discovery seed and omitted it here.
        if let Some(assessment) = &mut archive.assessment {
            assessment
                .benchmark_seed
                .get_or_insert(archive.config.benchmark_seed);
        }
        archive.validate()?;
        Ok(archive)
    }

    fn validate(&self) -> Result<(), String> {
        let actual = [
            &self.format[..],
            &self.engine_version,
            &self.benchmark_version,
            &self.generator_version,
            &self.mutation_version,
            &self.selection,
        ];
        let guided = self.config.guided.is_some();
        if actual != versions(&self.config)
            || self.address_version != babel::ADDRESS_VERSION
            || self.sampler_version != DISTRIBUTION_VERSION
            || (guided && self.assessment.is_some())
            || (!guided && self.guided_assessment.is_some())
            || self.architecture != ARCH
        {
            return Err("Unsupported research archive version or model architecture.".into());
        }
        self.config.validate()?;
        if self.supplied_hex.len() > self.config.width()
            || self.records.len() != self.work.models as usize
            || self.work.inference_calls > self.config.max_calls
            || self.history.len() > self.config.generations as usize
            || self.records.is_empty() != self.winner.is_none()
            || self.winner.is_some() != self.discovery.is_some()
            || self.winner.is_some() != self.winner_hex.is_some()
        {
            return Err("Inconsistent experiment counts or winner.".into());
        }
        let suite = self.config.discovery_tasks()?;
        let expected_calls =
            u64::from(crate::benchmark::inference_budget(&suite)) * u64::from(self.work.models);
        if u64::from(self.work.inference_calls) != expected_calls
            || (self.winner.is_none()
                && (self.assessment.is_some() || self.guided_assessment.is_some()))
            || self.work.guided.is_some() != guided
        {
            return Err("Work counters or test status disagree with the task suite.".into());
        }
        let starts = self
            .supplied_hex
            .iter()
            .map(|hex| BabelAddress::from_hex(hex).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        self.config.validate_starts(&starts)?;
        let mut slots = HashSet::new();
        for start in &self.input_lineages {
            if !slots.insert(start.slot)
                || self.supplied_hex.get(start.slot) != Some(&start.lineage.restore()?.to_hex())
            {
                return Err("Broken input lineage.".into());
            }
        }
        let mut ids = HashSet::new();
        for (i, node) in self.records.iter().enumerate() {
            if node.id.len() != 64
                || !node
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                || !ids.insert(&node.id)
                || node.root > i
                || node.generation >= self.config.generations
                || guided != node.score.fitness.is_some()
            {
                return Err("Invalid model identity or generation.".into());
            }
            match &node.origin {
                Origin::Mutation {
                    parent,
                    changes,
                    adaptive,
                    ..
                } => {
                    let adaptive_valid = match adaptive {
                        Some(edit) => {
                            self.config.method.adaptive()
                                && edit.operator < 3
                                && edit.mutation.validate().is_ok()
                        }
                        None => !self.config.method.adaptive(),
                    };
                    if !adaptive_valid
                        || *parent >= i
                        || self.records[*parent].root != node.root
                        || self.records[*parent].generation >= node.generation
                        || changes.is_empty()
                        || changes.len() > self.config.mutation.max_changes
                        || changes
                            .iter()
                            .any(|c| c.index >= PARAMETER_COUNT || c.before == c.after)
                    {
                        return Err("Invalid mutation lineage.".into());
                    }
                }
                Origin::Supplied { slot }
                    if *slot >= self.supplied_hex.len()
                        || node.generation != 0
                        || node.root != i =>
                {
                    return Err("Invalid supplied root.".into());
                }
                Origin::Sample { .. } if node.root != i => {
                    return Err("Invalid sampled root.".into());
                }
                _ => {}
            }
        }
        if let Some(i) = self.winner {
            if self.records.get(i).is_none()
                || self
                    .records
                    .iter()
                    .any(|r| r.rank(&self.records[i]).is_lt())
            {
                return Err("Invalid discovery winner.".into());
            }
            let expected = BabelAddress::from_hex(self.winner_hex.as_deref().unwrap())
                .map_err(|e| e.to_string())?;
            let discovery = self.discovery.as_ref().unwrap();
            let matches_profile = |p: &Profile, split, seed| {
                p.model_id == self.records[i].id
                    && (guided || p.family == Some(self.config.family))
                    && p.split == Some(split)
                    && p.benchmark_version == self.benchmark_version
                    && p.generator_version == self.generator_version
                    && p.examples.len() == p.task_count as usize
                    && p.examples.iter().all(|e| {
                        e.task.split == split
                            && (guided || e.task.family == self.config.family)
                            && e.task.seed == seed
                            && e.task.target.len() == e.generated.len()
                    })
            };
            if !matches_profile(discovery, Split::Discovery, self.config.benchmark_seed)
                || discovery.examples.iter().map(|e| &e.task).ne(suite.iter())
                || self.assessment.as_ref().is_some_and(|a| {
                    a.finalists == 0
                        || !matches_profile(
                            &a.validation,
                            Split::Validation,
                            a.benchmark_seed.unwrap_or(self.config.benchmark_seed),
                        )
                        || !matches_profile(
                            &a.held_out,
                            Split::HeldOut,
                            a.benchmark_seed.unwrap_or(self.config.benchmark_seed),
                        )
                        || a.confirmed
                            != (!a.exploratory
                                && confirmed(&a.validation, &a.held_out, a.finalists))
                })
            {
                return Err("Profiles do not belong to this winner and these splits.".into());
            }
            if let Some(assessment) = &self.guided_assessment {
                self.validate_guided_assessment(assessment, &suite, &self.records[i].id)?;
            }
            if self.restore(i)? != expected {
                return Err("Winner address differs from its lineage.".into());
            }
        }
        Ok(())
    }

    /// Rebuild one branch from the versioned generator and mutation seeds. Verify every edge and identity.
    pub fn restore(&self, index: usize) -> Result<BabelAddress, String> {
        let mut path = vec![];
        let mut i = index;
        let mut address = loop {
            let node = self.records.get(i).ok_or("Unknown lineage index.")?;
            match &node.origin {
                Origin::Sample { distribution, seed } => {
                    break generate(*distribution, u64::from(*seed));
                }
                Origin::Supplied { slot } => {
                    break BabelAddress::from_hex(
                        self.supplied_hex
                            .get(*slot)
                            .ok_or("Unknown supplied root.")?,
                    )
                    .map_err(|e| e.to_string())?;
                }
                Origin::Mutation { parent, .. } if *parent < i => {
                    path.push(i);
                    i = *parent;
                }
                _ => return Err("Broken lineage edge.".into()),
            }
        };
        if address.model_id() != self.records[i].id {
            return Err("Root identity mismatch.".into());
        }
        for child in path.into_iter().rev() {
            let Origin::Mutation {
                seed,
                changes,
                adaptive,
                ..
            } = &self.records[child].origin
            else {
                unreachable!()
            };
            let config = adaptive
                .as_ref()
                .map_or(&self.config.mutation, |edit| &edit.mutation);
            let (next, actual) = mutate(&address, config, u64::from(*seed))?;
            if &actual != changes || next.model_id() != self.records[child].id {
                return Err("Mutation replay mismatch.".into());
            }
            address = next;
        }
        Ok(address)
    }

    pub fn assess(&mut self, rounds: u32, finalists: u32) -> Result<&Assessment, String> {
        self.assess_with_seed(rounds, finalists, self.config.benchmark_seed)
    }

    pub fn assess_with_seed(
        &mut self,
        rounds: u32,
        finalists: u32,
        benchmark_seed: u32,
    ) -> Result<&Assessment, String> {
        self.assess_with_design(rounds, finalists, benchmark_seed, false)
    }

    pub fn assess_with_design(
        &mut self,
        rounds: u32,
        finalists: u32,
        benchmark_seed: u32,
        exploratory: bool,
    ) -> Result<&Assessment, String> {
        if self.config.guided.is_some() {
            return Err("Use a benchmark V2 assessment design for guided runs.".into());
        }
        if self.assessment.is_some() || finalists == 0 {
            return Err(
                "Assessment requires an untested frozen winner and a positive finalist count."
                    .into(),
            );
        }
        let mind = BabelMind::new(self.restore(self.winner.ok_or("Run has no winner.")?)?);
        let suite = |split| tasks(self.config.family, split, benchmark_seed, rounds);
        let validation = evaluate(&mind, &suite(Split::Validation)?);
        let held_out = evaluate(&mind, &suite(Split::HeldOut)?);
        let passed = !exploratory && confirmed(&validation, &held_out, finalists);
        Ok(self.assessment.insert(Assessment {
            exploratory,
            benchmark_seed: Some(benchmark_seed),
            validation,
            held_out,
            finalists,
            confirmed: passed,
        }))
    }
}

impl Archive {
    fn guided_suites(&self, seed: u32, rounds: u32) -> Result<Vec<v2::Suite>, String> {
        let guided = self
            .config
            .guided
            .as_ref()
            .ok_or("Expected a V2 archive.")?;
        Ok(guided
            .families
            .iter()
            .flat_map(|&family| {
                [
                    v2::Partition::Validation,
                    v2::Partition::Interpolation,
                    v2::Partition::Extrapolation,
                ]
                .map(|partition| v2::Suite {
                    family,
                    partition,
                    seed,
                    rounds,
                })
            })
            .collect())
    }

    fn validate_guided_assessment(
        &self,
        a: &GuidedAssessment,
        discovery: &[crate::benchmark::Task],
        id: &str,
    ) -> Result<(), String> {
        let suites = self.guided_suites(a.seed, a.rounds)?;
        if a.results.len() != suites.len() || a.comparisons < suites.len() as u32 {
            return Err("Incomplete V2 assessment design.".into());
        }
        let tasks = suites
            .iter()
            .map(|s| s.tasks())
            .collect::<Result<Vec<_>, _>>()?;
        v2::assert_disjoint(std::iter::once(discovery).chain(tasks.iter().map(Vec::as_slice)))?;
        for ((result, suite), tasks) in a.results.iter().zip(suites).zip(tasks) {
            v2::preflight(suite, a.comparisons)?;
            if result.profile.model_id != id
                || result.suite.family != suite.family
                || result.suite.partition != suite.partition
                || result.suite.seed != suite.seed
                || result.suite.rounds != suite.rounds
                || result.profile.benchmark_version != v2::VERSION
                || result.profile.generator_version != v2::GENERATOR
                || result
                    .profile
                    .examples
                    .iter()
                    .map(|row| &row.task)
                    .ne(&tasks)
                || result
                    .profile
                    .examples
                    .iter()
                    .any(|row| row.generated.len() != row.task.target.len())
            {
                return Err("V2 assessment tasks or model differ from the frozen design.".into());
            }
        }
        Ok(())
    }

    pub fn assess_guided(
        &mut self,
        seed: u32,
        rounds: u32,
        comparisons: u32,
        exploratory: bool,
    ) -> Result<&GuidedAssessment, String> {
        if self.guided_assessment.is_some() {
            return Err("This frozen winner already has a V2 assessment.".into());
        }
        let suites = self.guided_suites(seed, rounds)?;
        if comparisons < suites.len() as u32 {
            return Err("Count every family and independent split in the correction.".into());
        }
        let discovery = self.config.discovery_tasks()?;
        let tasks = suites
            .iter()
            .map(|s| s.tasks())
            .collect::<Result<Vec<_>, _>>()?;
        v2::assert_disjoint(
            std::iter::once(discovery.as_slice()).chain(tasks.iter().map(Vec::as_slice)),
        )?;
        for suite in &suites {
            v2::preflight(*suite, comparisons)?;
        }
        let mind = BabelMind::new(self.restore(self.winner.ok_or("Run has no winner.")?)?);
        let mut results = Vec::new();
        for suite in suites {
            let mut result = v2::assess(&mind, suite, comparisons)?;
            if exploratory {
                result.qualified = false;
            }
            results.push(result);
        }
        Ok(self.guided_assessment.insert(GuidedAssessment {
            seed,
            rounds,
            comparisons,
            exploratory,
            results,
        }))
    }
}
