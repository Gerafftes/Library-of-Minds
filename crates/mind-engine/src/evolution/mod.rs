//! Candidate-at-a-time local searches. Selection can only access the discovery suite.
mod archive;
pub mod es;
mod frozen;
mod lineage;
pub use archive::{Archive, Assessment, Origin, Record, Score};
pub(crate) use frozen::Anchor;
pub use frozen::{FrozenCoreConfig, FrozenCoreRun, FrozenCoreWork};
pub use lineage::{ModelLineage, StartingLineage};

use crate::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use crate::benchmark::{Family, Profile, Split, Task, evaluate, inference_budget, tasks, v2};
use crate::guided::{
    GuidedConfig,
    adaptive_mutation::{Adaptive, OperatorCounts},
    parameter_mask::Mask,
    score,
};
use crate::research_weights::{Distribution, MutationConfig, MutationMethod, generate, try_mutate};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashSet;
use std::rc::Rc;

pub const ENGINE_VERSION: &str = "research-engine-v1";
pub const MAX_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;
const MIB: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    Random,
    Structured,
    Hill,
    Evolution,
    AdaptiveHill,
    AdaptiveEvolution,
    LayerGuided,
    ReferenceGuided,
}

impl Method {
    fn population(self) -> bool {
        matches!(self, Self::Evolution | Self::AdaptiveEvolution)
    }

    fn hill(self) -> bool {
        matches!(
            self,
            Self::Hill | Self::AdaptiveHill | Self::LayerGuided | Self::ReferenceGuided
        )
    }

    fn adaptive(self) -> bool {
        matches!(
            self,
            Self::AdaptiveHill
                | Self::AdaptiveEvolution
                | Self::LayerGuided
                | Self::ReferenceGuided
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub method: Method,
    pub distribution: Distribution,
    pub family: Family,
    pub seed: u32,
    pub benchmark_seed: u32,
    pub rounds: u32,
    pub population: usize,
    pub parents: usize,
    pub elites: usize,
    pub immigrants: f64,
    pub generations: u32,
    pub patience: u32,
    pub max_calls: u32,
    pub memory_mib: usize,
    pub time_ms: u32,
    pub mutation: MutationConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guided: Option<GuidedConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<FrozenCoreConfig>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            method: Method::Evolution,
            distribution: Distribution::ArchitectureAware,
            family: Family::Character,
            seed: 1,
            benchmark_seed: 31,
            rounds: 1,
            population: 32,
            parents: 4,
            elites: 2,
            immigrants: 0.1,
            generations: 50,
            patience: 10,
            max_calls: 3200,
            memory_mib: 16,
            time_ms: 60_000,
            mutation: MutationConfig::default(),
            guided: None,
            frozen_core: None,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=64).contains(&self.population)
            || !(1..=crate::benchmark::MAX_ROUNDS).contains(&self.rounds)
            || !(1..=self.population).contains(&self.parents)
            || self.elites > self.parents
            || self.elites >= self.population && self.method.population()
            || !(0.0..=1.0).contains(&self.immigrants)
            || !(1..=100_000).contains(&self.generations)
            || !(1..=1_000_000).contains(&self.max_calls)
            || !(4..=64).contains(&self.memory_mib)
            || self.time_ms == 0
            || self.time_ms > 86_400_000
        {
            return Err("Invalid population, selection or resource budget.".into());
        }
        if let Some(frozen) = &self.frozen_core {
            frozen.validate(self)?;
        } else if let Some(guided) = &self.guided {
            guided.validate()?;
            if guided.reference.is_some() != (self.method == Method::ReferenceGuided) {
                return Err(
                    "Trained roots require explicitly labelled reference-guided search.".into(),
                );
            }
            if self.method == Method::LayerGuided && self.mutation.tensors.is_empty() {
                return Err("Layer-guided search requires a tensor selection.".into());
            }
        } else if self.method.adaptive()
            || matches!(
                self.mutation.method,
                MutationMethod::Tensor | MutationMethod::Block
            )
        {
            return Err("This search or mutation method requires benchmark V2.".into());
        }
        self.mutation.validate()
    }

    pub(crate) fn recorded_mutation(&self) -> Result<Cow<'_, MutationConfig>, String> {
        match &self.frozen_core {
            Some(frozen) => Ok(Cow::Owned(
                Mask::new(frozen.scope).mutation(&self.mutation, frozen.mutation_size)?,
            )),
            None => Ok(Cow::Borrowed(&self.mutation)),
        }
    }

    fn discovery_tasks(&self) -> Result<Vec<Task>, String> {
        if let Some(frozen) = &self.frozen_core {
            Ok(frozen.discovery(self)?.tasks)
        } else if let Some(guided) = &self.guided {
            let mut suite = Vec::new();
            for &family in &guided.families {
                suite.extend(
                    v2::Suite {
                        family,
                        partition: v2::Partition::Discovery,
                        seed: self.benchmark_seed,
                        rounds: self.rounds,
                    }
                    .tasks()?,
                );
            }
            v2::assert_disjoint([suite.as_slice()])?;
            Ok(suite)
        } else {
            tasks(
                self.family,
                Split::Discovery,
                self.benchmark_seed,
                self.rounds,
            )
        }
    }

    fn validate_starts(&self, starts: &[BabelAddress]) -> Result<(), String> {
        if self.frozen_core.is_some() && !starts.is_empty() {
            return Err("Phase 7.2 starts from its untrained initialization seed.".into());
        }
        if let Some(guided) = &self.guided {
            match &guided.reference {
                Some(origin) if starts.len() == 1 && starts[0].model_id() == origin.model_id => (),
                None if starts.is_empty() => (),
                _ => {
                    return Err(
                        "Starting address does not match the explicitly declared reference root."
                            .into(),
                    );
                }
            }
        }
        Ok(())
    }

    fn width(&self) -> usize {
        if self.method.hill() {
            1
        } else {
            self.population
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Generation {
    pub generation: u32,
    pub members: usize,
    pub mean: f64,
    pub best: f64,
    pub best_exact: f64,
    pub calls: u32,
}

#[derive(Default, Debug, Clone, Serialize, Deserialize)]
pub struct Work {
    pub models: u32,
    pub inference_calls: u32,
    pub tasks: u32,
    pub target_bytes: u32,
    pub cache_hits: u32,
    pub elapsed_ms: u32,
    pub peak_accounted_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guided: Option<GuidedWork>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<FrozenCoreWork>,
}

#[derive(Default, Debug, Clone, Serialize, Deserialize)]
pub struct GuidedWork {
    pub prompt_bytes: u64,
    pub processed_tokens: u64,
    pub proposal_micros: u64,
    pub resumed_calls: u32,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn now_micros() -> u64 {
    thread_local! { static START: std::time::Instant = std::time::Instant::now(); }
    START.with(|clock| clock.elapsed().as_micros() as u64)
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn now_micros() -> u64 {
    #[wasm_bindgen::prelude::wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = performance, js_name = now)]
        fn performance_now() -> f64;
    }
    (performance_now() * 1000.0) as u64
}

#[derive(Clone)]
struct Candidate {
    index: usize,
    address: Rc<BabelAddress>,
}

#[derive(Serialize)]
pub struct Progress<'a> {
    pub generation: u32,
    pub slot: usize,
    pub work: &'a Work,
    pub best: Option<&'a Score>,
    pub last_generation: Option<&'a Generation>,
    pub stop_reason: Option<&'a str>,
    pub operator_counts: Option<&'a [OperatorCounts; 3]>,
}

pub struct Session {
    config: Config,
    starts: Vec<BabelAddress>,
    input_lineages: Vec<StartingLineage>,
    suite: Vec<Task>,
    cost: u32,
    records: Vec<Record>,
    seen: HashSet<String>,
    parents: Vec<Candidate>,
    next: Vec<Candidate>,
    best: Option<Candidate>,
    best_profile: Option<Profile>,
    workspace: Option<BabelMind>,
    history: Vec<Generation>,
    work: Work,
    generation: u32,
    slot: usize,
    sum: f64,
    generation_start_best: f64,
    stale: u32,
    stream: u32,
    charged: usize,
    reason: Option<String>,
    adaptive: Adaptive,
    guided_cost: (u64, u64),
    frozen: Option<frozen::Search>,
}

impl Session {
    pub fn new(config: Config, starts: Vec<BabelAddress>) -> Result<Self, String> {
        config.validate()?;
        config.validate_starts(&starts)?;
        if starts.len() > config.width()
            || !starts.is_empty() && matches!(config.method, Method::Random | Method::Structured)
        {
            return Err(
                "Use at most one starting population with hill climbing or evolution.".into(),
            );
        }
        let unique: HashSet<_> = starts.iter().map(BabelAddress::model_id).collect();
        if unique.len() != starts.len() {
            return Err("Starting models must be distinct.".into());
        }
        let frozen = config
            .frozen_core
            .as_ref()
            .map(|f| frozen::Search::new(f, &config))
            .transpose()?;
        let suite = if frozen.is_some() {
            vec![]
        } else {
            config.discovery_tasks()?
        };
        let tasks = frozen
            .as_ref()
            .map_or(suite.as_slice(), |f| f.bank.tasks.as_slice());
        let advanced = config.guided.is_some() || frozen.is_some();
        let guided_cost = tasks.iter().fold((0, 0), |(prompt, processed), task| {
            let streams = if task.output_budget() == 1 { 1 } else { 2 };
            let prefill = task.prompt.len() as u64;
            (
                prompt + prefill,
                processed + (prefill + task.output_budget() as u64 - 1) * streams,
            )
        });
        let cost = inference_budget(tasks);
        if cost > config.max_calls {
            return Err("Budget cannot evaluate one complete discovery suite.".into());
        }
        // Decode workspace, KV caches, bounded mutation/statistics scratch, population and raw + hex roots.
        let retained = if config.method.population() {
            2 * config.parents
        } else {
            2
        };
        let anchored = usize::from(frozen.is_some());
        let charged = 3 * MIB
            + (retained + 3 + 3 * starts.len() + 3 * anchored) * ADDRESS_BYTES
            + tasks.len() * if anchored > 0 { 4608 } else { 2048 };
        if charged + 4096 > config.memory_mib * MIB {
            return Err("Memory budget cannot hold this population.".into());
        }
        Ok(Self {
            config,
            starts,
            input_lineages: vec![],
            suite,
            cost,
            records: vec![],
            seen: HashSet::new(),
            parents: vec![],
            next: vec![],
            best: None,
            best_profile: None,
            workspace: None,
            history: vec![],
            work: Work {
                peak_accounted_bytes: charged,
                guided: advanced.then(GuidedWork::default),
                frozen_core: frozen.as_ref().map(|_| FrozenCoreWork::default()),
                ..Default::default()
            },
            generation: 0,
            slot: 0,
            sum: 0.,
            generation_start_best: f64::NEG_INFINITY,
            stale: 0,
            stream: 0,
            charged,
            reason: None,
            adaptive: Adaptive::default(),
            guided_cost,
            frozen,
        })
    }

    pub fn attach_lineages(&mut self, lineages: Vec<StartingLineage>) -> Result<(), String> {
        if !self.input_lineages.is_empty() || self.work.models != 0 {
            return Err("Starting lineage is already frozen.".into());
        }
        let mut slots = HashSet::new();
        for start in &lineages {
            if !slots.insert(start.slot)
                || self.starts.get(start.slot) != Some(&start.lineage.restore()?)
            {
                return Err("Starting lineage does not reconstruct its supplied address.".into());
            }
        }
        let bytes = serde_json::to_vec(&lineages)
            .map_err(|e| e.to_string())?
            .len();
        if self.charged + bytes > self.config.memory_mib * MIB {
            return Err("Starting lineage exceeds the memory budget.".into());
        }
        self.charged += bytes;
        self.work.peak_accounted_bytes = self.charged;
        self.input_lineages = lineages;
        Ok(())
    }

    pub fn progress(&self) -> Progress<'_> {
        Progress {
            generation: self.generation,
            slot: self.slot,
            work: &self.work,
            best: self.best.as_ref().map(|b| &self.records[b.index].score),
            last_generation: self.history.last(),
            stop_reason: self.reason.as_deref(),
            operator_counts: self
                .config
                .method
                .adaptive()
                .then_some(&self.adaptive.counts),
        }
    }

    pub fn stopped(&self) -> bool {
        self.reason.is_some()
    }
    pub fn stop(&mut self, reason: &str) {
        if self.reason.is_none() {
            self.reason = Some(reason.to_owned());
        }
    }
    pub fn best_address(&self) -> Option<&BabelAddress> {
        self.best.as_ref().map(|c| c.address.as_ref())
    }
    pub fn records(&self) -> &[Record] {
        &self.records
    }
    pub fn history(&self) -> &[Generation] {
        &self.history
    }
    pub fn update_elapsed(&mut self, elapsed_ms: u32) {
        self.work.elapsed_ms = self.work.elapsed_ms.max(elapsed_ms);
    }

    fn limits(&mut self) {
        if self.work.inference_calls + self.cost > self.config.max_calls {
            self.stop("inference_budget");
        }
        if self.work.elapsed_ms >= self.config.time_ms {
            self.stop("time_budget");
        }
    }

    fn propose(&mut self) -> Result<Option<(BabelAddress, Origin)>, String> {
        // Odd multiplier permutes u32 positions; all seeds stay lossless in browser JSON.
        let seed = self
            .config
            .seed
            .wrapping_add(self.stream.wrapping_mul(0x9e37_79b9));
        self.stream = self.stream.wrapping_add(1);
        if let Some(frozen) = &self.frozen
            && self.records.is_empty()
        {
            return Ok(Some((frozen.anchor.root.clone(), Origin::Seeded)));
        }
        if self.generation == 0 && self.slot < self.starts.len() {
            return Ok(Some((
                self.starts[self.slot].clone(),
                Origin::Supplied { slot: self.slot },
            )));
        }
        let immigrants = (self.config.immigrants * self.config.population as f64).round() as usize;
        let parents = match self.config.method {
            method if method.hill() => self.best.as_slice(),
            method
                if method.population()
                    && self.generation > 0
                    && self.slot < self.config.population.saturating_sub(immigrants) =>
            {
                self.parents.as_slice()
            }
            _ => &[],
        };
        if !parents.is_empty() {
            let first = self.slot.saturating_sub(self.config.elites) % parents.len();
            let adaptive = self
                .config
                .method
                .adaptive()
                .then(|| self.adaptive.proposal(seed, &self.config.mutation));
            let mutation = self
                .frozen
                .as_ref()
                .map_or(&self.config.mutation, |f| &f.mutation);
            for offset in 0..parents.len() {
                let parent = &parents[(first + offset) % parents.len()];
                if let Some((child, changes)) = try_mutate(
                    &parent.address,
                    adaptive.as_ref().map_or(mutation, |(_, cfg)| cfg),
                    u64::from(seed),
                )? {
                    return Ok(Some((
                        child,
                        Origin::Mutation {
                            parent: parent.index,
                            seed,
                            changes,
                            adaptive: adaptive.map(|(operator, mutation)| archive::AdaptiveEdit {
                                operator,
                                mutation,
                            }),
                        },
                    )));
                }
            }
            if self.config.method.hill() || immigrants == 0 {
                return Ok(None);
            }
            // All selected parents are exhausted. The configured newcomer sampler can still advance evolution.
        }
        let distribution = if self.config.method == Method::Random {
            Distribution::Uniform
        } else {
            self.config.distribution
        };
        let address = match &self.frozen {
            Some(frozen) => frozen.anchor.sample(distribution, seed),
            None => generate(distribution, u64::from(seed)),
        };
        Ok(Some((address, Origin::Sample { distribution, seed })))
    }

    /// Perform at most one new evaluation. Elites share both address storage and scores.
    pub fn step(&mut self, elapsed_ms: u32) -> Result<(), String> {
        self.update_elapsed(elapsed_ms);
        self.limits();
        if self.stopped() {
            return Ok(());
        }
        for _ in 0..64 {
            let start = self.work.guided.as_ref().map(|_| now_micros());
            let proposal = self.propose()?;
            if let Some(work) = &mut self.work.guided {
                work.proposal_micros += now_micros().saturating_sub(start.unwrap());
            }
            let Some((address, origin)) = proposal else {
                self.stop("mutation_exhausted");
                return Ok(());
            };
            if let Some(frozen) = &self.frozen {
                let mask = &frozen.anchor.mask;
                if !mask.same_frozen(&frozen.anchor.root, &address)
                    || matches!(&origin, Origin::Mutation { changes, .. } if !mask.accepts(changes))
                {
                    return Err("Proposal changes a frozen Q8 parameter.".into());
                }
            }
            let id = address.model_id();
            if self.seen.contains(&id) {
                self.work.cache_hits += 1;
                continue;
            }
            let charge = 2048 + origin.change_count() * 64;
            if self.charged + charge > self.config.memory_mib * MIB {
                self.stop("memory_budget");
                return Ok(());
            }
            self.charged += charge;
            self.work.peak_accounted_bytes = self.charged;
            match &mut self.workspace {
                Some(mind) => mind.replace_address(address.clone()),
                None => self.workspace = Some(BabelMind::new(address.clone())),
            }
            let mind = self.workspace.as_ref().unwrap();
            let mut metrics = None;
            let mut processed_tokens = self.guided_cost.1;
            let profile = if let Some(search) = &mut self.frozen {
                let config = self.config.frozen_core.as_ref().unwrap();
                let work = self.work.frozen_core.as_mut().unwrap();
                let cache = if config.cache_enabled() {
                    if search.cache.is_none() {
                        search.cache = Some(search.bank.readout_inputs(mind));
                        work.transformer_calls += self.cost;
                    } else {
                        processed_tokens = 0;
                    }
                    work.cached_readouts += self.cost;
                    search.cache.as_deref()
                } else {
                    work.transformer_calls += self.cost;
                    None
                };
                work.readouts += self.cost;
                match &origin {
                    Origin::Mutation { changes, .. } => {
                        work.mutations += 1;
                        work.mutated_codes += changes.len() as u64;
                        work.mutation_delta_q8 += changes
                            .iter()
                            .map(|c| u64::from(c.before.abs_diff(c.after)))
                            .sum::<u64>();
                    }
                    Origin::Sample { .. } => {
                        let (count, delta) = search
                            .anchor
                            .mask
                            .sample_distance(&search.anchor.root, &address);
                        work.independent_samples += 1;
                        work.sampled_codes_changed += count;
                        work.sample_delta_q8 += delta;
                    }
                    _ => (),
                }
                let result = search.bank.evaluate(mind, cache);
                metrics = Some(result.metrics);
                result.profile
            } else if self.config.guided.is_some() {
                v2::evaluate_discovery(mind, &self.suite)
            } else {
                evaluate(mind, &self.suite)
            };
            let mut result = Score::from(&profile);
            if let Some(config) = &self.config.guided {
                result.fitness = Some(score(&profile, config));
            }
            if let Some(config) = &self.config.frozen_core {
                result.fitness = Some(
                    config
                        .fitness
                        .score(result.mean_log_probability, metrics.as_ref().unwrap()),
                );
                result.frozen_core = metrics;
            }
            if let Origin::Mutation {
                parent,
                adaptive: Some(edit),
                ..
            } = &origin
            {
                self.adaptive.observe(
                    edit.operator,
                    result.value() > self.records[*parent].score.value(),
                );
            }
            debug_assert_eq!(profile.inference_calls, self.cost);
            let index = self.records.len();
            let root = match &origin {
                Origin::Mutation { parent, .. } => self.records[*parent].root,
                _ => index,
            };
            self.seen.insert(id.clone());
            self.records.push(Record {
                id,
                generation: self.generation,
                root,
                origin,
                score: result,
            });
            self.work.models += 1;
            self.work.inference_calls += profile.inference_calls;
            self.work.tasks += profile.task_count;
            self.work.target_bytes += profile.target_bytes;
            if let Some(work) = &mut self.work.guided {
                work.prompt_bytes += self.guided_cost.0;
                work.processed_tokens += processed_tokens;
            }
            let candidate = Candidate {
                index,
                address: Rc::new(address),
            };
            if self
                .best
                .as_ref()
                .is_none_or(|b| self.records[index].rank(&self.records[b.index]).is_lt())
            {
                self.best = Some(candidate.clone());
                self.best_profile = Some(profile);
            }
            self.sum += self.records[index].score.value();
            if self.config.method.population() {
                self.next.push(candidate);
                self.next
                    .sort_by(|a, b| self.records[a.index].rank(&self.records[b.index]));
                self.next.truncate(self.config.parents);
            }
            if self.config.method.population()
                && self.generation > 0
                && self.slot == self.config.elites
            {
                self.work.cache_hits += self.config.elites as u32;
            }
            self.slot += 1;
            if self.slot == self.config.width() {
                self.finish_generation();
            }
            self.limits();
            return Ok(());
        }
        self.stop("duplicate_limit");
        Ok(())
    }

    fn record_generation(&mut self) {
        let best = &self.records[self.best.as_ref().unwrap().index].score;
        self.history.push(Generation {
            generation: self.generation,
            members: self.slot,
            mean: self.sum / self.slot as f64,
            best: best.value(),
            best_exact: best.exact_rate,
            calls: self.work.inference_calls,
        });
    }

    fn finish_generation(&mut self) {
        self.record_generation();
        let best = &self.records[self.best.as_ref().unwrap().index].score;
        self.stale = if best.value() > self.generation_start_best {
            0
        } else {
            self.stale + 1
        };
        self.generation_start_best = best.value();
        self.generation += 1;
        if self.generation >= self.config.generations {
            self.stop("generation_limit");
        }
        if self.config.patience > 0 && self.stale >= self.config.patience {
            self.stop("plateau");
        }
        self.parents = std::mem::take(&mut self.next);
        self.slot = 0;
        self.sum = 0.;
        if !self.stopped() && self.config.method.population() {
            for elite in self.parents.iter().take(self.config.elites) {
                self.next.push(elite.clone());
                self.sum += self.records[elite.index].score.value();
                self.slot += 1;
            }
        }
    }
}

const CHECKPOINT_FORMAT: &str = "library-of-minds-guided-checkpoint-v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    format: String,
    config: Config,
    starts: Vec<String>,
    models: u32,
    winner_id: Option<String>,
    sequence_sha256: String,
    elapsed_ms: u32,
    previous_replay_calls: u32,
}

fn sequence_digest(records: &[Record]) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    for record in records {
        digest.update(record.id.as_bytes());
    }
    format!("{:x}", digest.finalize())
}

impl Session {
    pub fn checkpoint(&self, elapsed_ms: u32) -> Result<String, String> {
        let Some(format) = checkpoint_format(&self.config).filter(|_| !self.stopped()) else {
            return Err("Pause an active guided search before saving a checkpoint.".into());
        };
        let checkpoint = Checkpoint {
            format: format.into(),
            config: self.config.clone(),
            starts: self.starts.iter().map(BabelAddress::to_hex).collect(),
            models: self.work.models,
            winner_id: self.best.as_ref().map(|b| self.records[b.index].id.clone()),
            sequence_sha256: sequence_digest(&self.records),
            elapsed_ms: self.work.elapsed_ms.max(elapsed_ms),
            previous_replay_calls: self.work.guided.as_ref().unwrap().resumed_calls,
        };
        serde_json::to_string(&checkpoint).map_err(|e| e.to_string())
    }

    /// The bounded prefix is recomputed to restore the adaptive state without trusting imported scores.
    pub fn resume_checkpoint(text: &str) -> Result<Self, String> {
        if text.len() > 3 * ADDRESS_BYTES {
            return Err("Guided checkpoint exceeds the file limit.".into());
        }
        let Checkpoint {
            format,
            config,
            starts,
            models,
            winner_id,
            sequence_sha256,
            elapsed_ms,
            previous_replay_calls,
        } = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if checkpoint_format(&config) != Some(format.as_str()) || elapsed_ms >= config.time_ms {
            return Err("Unsupported, expired or finished guided checkpoint.".into());
        }
        let starts = starts
            .iter()
            .map(|hex| BabelAddress::from_hex(hex).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut session = Self::new(config, starts)?;
        if models >= session.config.max_calls / session.cost {
            return Err("Checkpoint exceeds the configured discovery budget.".into());
        }
        while session.work.models < models && !session.stopped() {
            session.step(0)?;
        }
        if session.work.models != models
            || session.stopped()
            || sequence_digest(&session.records) != sequence_sha256
            || session.best.as_ref().map(|b| &session.records[b.index].id) != winner_id.as_ref()
        {
            return Err("Checkpoint does not reproduce the saved search state.".into());
        }
        session.work.guided.as_mut().unwrap().resumed_calls =
            previous_replay_calls.saturating_add(session.work.inference_calls);
        session.update_elapsed(elapsed_ms);
        Ok(session)
    }
}

fn checkpoint_format(config: &Config) -> Option<&'static str> {
    if config.frozen_core.is_some() {
        Some(frozen::CHECKPOINT)
    } else {
        config.guided.as_ref().map(|_| CHECKPOINT_FORMAT)
    }
}
