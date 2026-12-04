use super::{Config, ENGINE_VERSION, Generation, MAX_ARCHIVE_BYTES, Session, Work};
use crate::babel::{self, BabelAddress, BabelMind};
use crate::benchmark::{
    BENCHMARK_VERSION, GENERATOR_VERSION, Profile, Split, confirmed, evaluate, tasks,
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
    },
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
        }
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
            .mean_log_probability
            .total_cmp(&self.score.mean_log_probability)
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
}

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

impl Session {
    /// Consume the search so no held-out result can ever flow back into selection.
    pub fn finish(mut self, runtime: String) -> Result<Archive, String> {
        if self.slot > 0 && self.work.inference_calls > self.history.last().map_or(0, |g| g.calls) {
            self.record_generation();
        }
        let reason = self
            .reason
            .ok_or("Freeze the search before testing a finalist.")?;
        Ok(Archive {
            format: FORMAT.into(),
            engine_version: ENGINE_VERSION.into(),
            benchmark_version: BENCHMARK_VERSION.into(),
            generator_version: GENERATOR_VERSION.into(),
            address_version: babel::ADDRESS_VERSION.into(),
            mutation_version: MUTATION_VERSION.into(),
            sampler_version: DISTRIBUTION_VERSION.into(),
            architecture: ARCH,
            selection: SELECTION.into(),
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
        if self.format != FORMAT
            || self.address_version != babel::ADDRESS_VERSION
            || self.engine_version != ENGINE_VERSION
            || self.benchmark_version != BENCHMARK_VERSION
            || self.generator_version != GENERATOR_VERSION
            || self.sampler_version != DISTRIBUTION_VERSION
            || self.mutation_version != MUTATION_VERSION
            || self.selection != SELECTION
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
        let suite = tasks(
            self.config.family,
            Split::Discovery,
            self.config.benchmark_seed,
            self.config.rounds,
        )?;
        let expected_calls =
            u64::from(crate::benchmark::inference_budget(&suite)) * u64::from(self.work.models);
        if u64::from(self.work.inference_calls) != expected_calls
            || (self.winner.is_none() && self.assessment.is_some())
        {
            return Err("Work counters or test status disagree with the task suite.".into());
        }
        for source in &self.supplied_hex {
            BabelAddress::from_hex(source).map_err(|e| e.to_string())?;
        }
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
            {
                return Err("Invalid model identity or generation.".into());
            }
            match &node.origin {
                Origin::Mutation {
                    parent, changes, ..
                } => {
                    if *parent >= i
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
                    && p.family == Some(self.config.family)
                    && p.split == Some(split)
                    && p.benchmark_version == BENCHMARK_VERSION
                    && p.generator_version == GENERATOR_VERSION
                    && p.examples.len() == p.task_count as usize
                    && p.examples.iter().all(|e| {
                        e.task.split == split
                            && e.task.family == self.config.family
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
            let Origin::Mutation { seed, changes, .. } = &self.records[child].origin else {
                unreachable!()
            };
            let (next, actual) = mutate(&address, &self.config.mutation, u64::from(*seed))?;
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
