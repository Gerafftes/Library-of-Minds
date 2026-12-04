//! Candidate-at-a-time local searches. Selection can only access the discovery suite.
mod archive;
mod lineage;
pub use archive::{Archive, Assessment, Origin, Record, Score};
pub use lineage::{ModelLineage, StartingLineage};

use crate::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use crate::benchmark::{Family, Profile, Split, Task, evaluate, inference_budget, tasks};
use crate::research_weights::{Distribution, MutationConfig, generate, try_mutate};
use serde::{Deserialize, Serialize};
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
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=64).contains(&self.population)
            || !(1..=crate::benchmark::MAX_ROUNDS).contains(&self.rounds)
            || !(1..=self.population).contains(&self.parents)
            || self.elites > self.parents
            || self.elites >= self.population && self.method == Method::Evolution
            || !(0.0..=1.0).contains(&self.immigrants)
            || !(1..=100_000).contains(&self.generations)
            || !(1..=1_000_000).contains(&self.max_calls)
            || !(4..=64).contains(&self.memory_mib)
            || self.time_ms == 0
            || self.time_ms > 86_400_000
        {
            return Err("Invalid population, selection or resource budget.".into());
        }
        self.mutation.validate()
    }

    fn width(&self) -> usize {
        if self.method == Method::Hill {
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
}

impl Session {
    pub fn new(config: Config, starts: Vec<BabelAddress>) -> Result<Self, String> {
        config.validate()?;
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
        let suite = tasks(
            config.family,
            Split::Discovery,
            config.benchmark_seed,
            config.rounds,
        )?;
        let cost = inference_budget(&suite);
        if cost > config.max_calls {
            return Err("Budget cannot evaluate one complete discovery suite.".into());
        }
        // Decode workspace, KV caches, bounded mutation/statistics scratch, population and raw + hex roots.
        let retained = match config.method {
            Method::Evolution => 2 * config.parents,
            _ => 2,
        };
        let charged =
            3 * MIB + (retained + 3 + 3 * starts.len()) * ADDRESS_BYTES + suite.len() * 2048;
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
        if self.generation == 0 && self.slot < self.starts.len() {
            return Ok(Some((
                self.starts[self.slot].clone(),
                Origin::Supplied { slot: self.slot },
            )));
        }
        let immigrants = (self.config.immigrants * self.config.population as f64).round() as usize;
        let parents = match self.config.method {
            Method::Hill => self.best.as_slice(),
            Method::Evolution
                if self.generation > 0
                    && self.slot < self.config.population.saturating_sub(immigrants) =>
            {
                self.parents.as_slice()
            }
            _ => &[],
        };
        if !parents.is_empty() {
            let first = self.slot.saturating_sub(self.config.elites) % parents.len();
            for offset in 0..parents.len() {
                let parent = &parents[(first + offset) % parents.len()];
                if let Some((child, changes)) =
                    try_mutate(&parent.address, &self.config.mutation, u64::from(seed))?
                {
                    return Ok(Some((
                        child,
                        Origin::Mutation {
                            parent: parent.index,
                            seed,
                            changes,
                        },
                    )));
                }
            }
            if self.config.method == Method::Hill || immigrants == 0 {
                return Ok(None);
            }
            // All selected parents are exhausted. The configured newcomer sampler can still advance evolution.
        }
        let distribution = if self.config.method == Method::Random {
            Distribution::Uniform
        } else {
            self.config.distribution
        };
        Ok(Some((
            generate(distribution, u64::from(seed)),
            Origin::Sample { distribution, seed },
        )))
    }

    /// Perform at most one new evaluation. Elites share both address storage and scores.
    pub fn step(&mut self, elapsed_ms: u32) -> Result<(), String> {
        self.update_elapsed(elapsed_ms);
        self.limits();
        if self.stopped() {
            return Ok(());
        }
        for _ in 0..64 {
            let Some((address, origin)) = self.propose()? else {
                self.stop("mutation_exhausted");
                return Ok(());
            };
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
            let profile = evaluate(self.workspace.as_ref().unwrap(), &self.suite);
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
                score: Score::from(&profile),
            });
            self.work.models += 1;
            self.work.inference_calls += profile.inference_calls;
            self.work.tasks += profile.task_count;
            self.work.target_bytes += profile.target_bytes;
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
            self.sum += self.records[index].score.mean_log_probability;
            if self.config.method == Method::Evolution {
                self.next.push(candidate);
                self.next
                    .sort_by(|a, b| self.records[a.index].rank(&self.records[b.index]));
                self.next.truncate(self.config.parents);
            }
            if self.config.method == Method::Evolution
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
            best: best.mean_log_probability,
            best_exact: best.exact_rate,
            calls: self.work.inference_calls,
        });
    }

    fn finish_generation(&mut self) {
        self.record_generation();
        let best = &self.records[self.best.as_ref().unwrap().index].score;
        self.stale = if best.mean_log_probability > self.generation_start_best {
            0
        } else {
            self.stale + 1
        };
        self.generation_start_best = best.mean_log_probability;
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
        if !self.stopped() && self.config.method == Method::Evolution {
            for elite in self.parents.iter().take(self.config.elites) {
                self.next.push(elite.clone());
                self.sum += self.records[elite.index].score.mean_log_probability;
                self.slot += 1;
            }
        }
    }
}
