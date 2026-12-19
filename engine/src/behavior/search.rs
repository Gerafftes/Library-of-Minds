use std::collections::{BTreeMap, VecDeque};

use crate::EMBEDDING_DIM;
use crate::babel::{BabelAddress, BabelMind};
use crate::evolution::{Anchor, now_micros};
use crate::guided::frozen_core::{Bank, Suite};
use crate::guided::parameter_mask::{Description, MutationSize, Scope, TensorChecksum};
use crate::research_weights::{
    DISTRIBUTION_VERSION, Distribution, MUTATION_VERSION, MutationConfig, mutate,
};
use crate::rng::{SPLITMIX_GAMMA, splitmix_finalize};
use serde::{Deserialize, Serialize};

use super::atlas::{
    Atlas, Group, Independent, Limits, MAX_ARCHIVE_BYTES, Model, Origin, Quality, Work,
};
use super::profile::Profile;

const SEARCH_VERSION: &str = "behavioral-search-v1";
const PARENTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    RandomSearch,
    StandardEvolution,
    MapElites,
}

impl Method {
    fn group(self) -> Group {
        match self {
            Self::RandomSearch => Group::RandomSearch,
            Self::StandardEvolution => Group::StandardEvolution,
            Self::MapElites => Group::MapElites,
        }
    }

    fn population_capacity(self) -> usize {
        if self == Self::StandardEvolution {
            PARENTS
        } else {
            0
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub method: Method,
    pub scope: Scope,
    pub initialization_seed: String,
    pub search_seed: u32,
    pub distribution: Distribution,
    pub initial_population: u32,
    pub mutation_count: usize,
    pub mutation_strength: u8,
}

impl Config {
    fn validate(&self, candidate_budget: u32) -> Result<(), String> {
        if !(1..=64.min(candidate_budget)).contains(&self.initial_population)
            || !(1..=1024).contains(&self.mutation_count)
            || !(1..=127).contains(&self.mutation_strength)
        {
            return Err("Invalid initial population or absolute Q8 mutation size.".into());
        }
        Ok(())
    }

    fn mutation(&self, anchor: &Anchor) -> Result<MutationConfig, String> {
        anchor.mask.mutation(
            &MutationConfig {
                strength: self.mutation_strength,
                ..MutationConfig::default()
            },
            MutationSize::Absolute {
                count: self.mutation_count,
            },
        )
    }

    fn sample_seed(&self, sequence: u32) -> u32 {
        // Odd multiplication permutes the u32 proposal positions.
        self.search_seed
            .wrapping_add(sequence.wrapping_mul(0x9e37_79b9))
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Event {
    ordinal: u32,
    id: String,
    origin: Origin,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Search {
    version: String,
    distribution_version: String,
    mutation_version: String,
    config: Config,
    root_id: String,
    mask: Description,
    frozen_checksums: Vec<TensorChecksum>,
    population: Vec<String>,
    lineage: VecDeque<Event>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    atlas: Atlas,
    search: Option<Search>,
}

pub struct Run {
    checkpoint: Checkpoint,
    bank: Bank,
    anchor: Option<Anchor>,
    readout_cache: Option<Vec<[f32; EMBEDDING_DIM]>>,
}

#[derive(Serialize)]
struct CellView<'a> {
    #[serde(flatten)]
    cell: &'a super::Cell,
    quality: Quality,
}

#[derive(Serialize)]
struct View<'a> {
    group: Group,
    title: &'a str,
    suite: Suite,
    config: Option<&'a Config>,
    root_id: Option<&'a str>,
    mask: Option<&'a Description>,
    cells: BTreeMap<usize, CellView<'a>>,
    stats: super::Stats,
    work: &'a Work,
    logit_budget: u32,
    has_budget: bool,
}

impl Run {
    pub fn mapping(
        suite: Suite,
        group: Group,
        title: String,
        budget: u32,
        limits: Limits,
    ) -> Result<Self, String> {
        let bank = suite.behavior_bank()?;
        limits.check(budget, bank.tasks.len(), 0)?;
        let atlas = Atlas::new(suite, group, title, budget, limits);
        atlas.validate(&bank)?;
        Ok(Self {
            checkpoint: Checkpoint {
                atlas,
                search: None,
            },
            bank,
            anchor: None,
            readout_cache: None,
        })
    }

    pub fn search(
        suite: Suite,
        config: Config,
        budget: u32,
        limits: Limits,
    ) -> Result<Self, String> {
        let bank = suite.behavior_bank()?;
        limits.check(
            budget,
            bank.tasks.len(),
            config.method.population_capacity(),
        )?;
        config.validate(budget / bank.tasks.len() as u32)?;
        let anchor = Anchor::seeded(&config.initialization_seed, config.scope)?;
        let group = config.method.group();
        let title = format!(
            "{} · {} · {}",
            config.initialization_seed, config.search_seed, budget
        );
        let atlas = Atlas::new(suite, group, title, budget, limits);
        atlas.validate(&bank)?;
        Ok(Self {
            checkpoint: Checkpoint {
                atlas,
                search: Some(Search {
                    version: SEARCH_VERSION.into(),
                    distribution_version: DISTRIBUTION_VERSION.into(),
                    mutation_version: MUTATION_VERSION.into(),
                    root_id: anchor.root.model_id(),
                    mask: anchor.mask.description(),
                    frozen_checksums: anchor.mask.frozen_checksums(&anchor.root),
                    config,
                    population: Vec::new(),
                    lineage: VecDeque::new(),
                }),
            },
            bank,
            anchor: Some(anchor),
            readout_cache: None,
        })
    }

    pub fn atlas(&self) -> &Atlas {
        &self.checkpoint.atlas
    }

    pub fn bank(&self) -> &Bank {
        &self.bank
    }

    pub fn is_search(&self) -> bool {
        self.checkpoint.search.is_some()
    }

    pub fn root_address(&self) -> Option<&BabelAddress> {
        self.anchor.as_ref().map(|anchor| &anchor.root)
    }

    pub fn export(&self) -> Result<String, String> {
        let text = serde_json::to_string(&self.checkpoint).map_err(|error| error.to_string())?;
        if text.len() > self.atlas().limits.archive_mib * 1024 * 1024 {
            return Err("Serialized experiment exceeds the configured archive size.".into());
        }
        Ok(text)
    }

    pub fn import(text: &str) -> Result<Self, String> {
        if text.len() > MAX_ARCHIVE_BYTES {
            return Err("Atlas archive exceeds 64 MiB.".into());
        }
        let checkpoint: Checkpoint =
            serde_json::from_str(text).map_err(|error| error.to_string())?;
        let atlas = &checkpoint.atlas;
        let bank = atlas.suite.behavior_bank()?;
        let population = checkpoint
            .search
            .as_ref()
            .map_or(0, |s| s.config.method.population_capacity());
        atlas
            .limits
            .check(atlas.logit_budget, bank.tasks.len(), population)?;
        if text.len() > atlas.limits.archive_mib * 1024 * 1024 {
            return Err("Atlas archive exceeds its configured size.".into());
        }
        atlas.validate(&bank)?;
        let anchor = checkpoint
            .search
            .as_ref()
            .map(|search| verify_search(atlas, search, bank.tasks.len()))
            .transpose()?;
        let pool = checkpoint
            .search
            .as_ref()
            .map_or(&[][..], |s| &s.population[..]);
        if atlas.models.keys().any(|id| !retained(atlas, pool, id)) {
            return Err("Archive contains unreferenced model weights.".into());
        }
        Ok(Self {
            checkpoint,
            bank,
            anchor,
            readout_cache: None,
        })
    }

    pub fn view(&self) -> Result<String, String> {
        let atlas = self.atlas();
        let search = &self.checkpoint.search;
        let cells = atlas
            .cells
            .iter()
            .map(|(&key, cell)| {
                (
                    key,
                    CellView {
                        cell,
                        quality: Quality::from_profile(&atlas.models[&cell.elite_id].profile),
                    },
                )
            })
            .collect();
        serde_json::to_string(&View {
            group: atlas.group,
            title: &atlas.title,
            suite: atlas.suite,
            config: search.as_ref().map(|s| &s.config),
            root_id: search.as_ref().map(|s| s.root_id.as_str()),
            mask: search.as_ref().map(|s| &s.mask),
            cells,
            stats: atlas.stats(),
            work: &atlas.work,
            logit_budget: atlas.logit_budget,
            has_budget: atlas.has_budget(),
        })
        .map_err(|error| error.to_string())
    }

    pub fn attach_independent(&mut self, id: &str, result: Independent) -> Result<(), String> {
        result.check(self.atlas().suite.benchmark)?;
        let model = self
            .checkpoint
            .atlas
            .models
            .get_mut(id)
            .ok_or("Model is absent from the archive.")?;
        model.independent = Some(result);
        Ok(())
    }

    pub fn add(&mut self, address: BabelAddress, origin: Origin) -> Result<(), String> {
        if self.is_search() || !self.atlas().has_budget() || !origin.valid() {
            return Err("No mapping budget remains, or the model provenance is invalid.".into());
        }
        self.evaluate(address, origin, now_micros());
        Ok(())
    }

    pub fn step(&mut self) -> Result<bool, String> {
        if !self.atlas().has_budget() {
            return Ok(false);
        }
        let started = now_micros();
        let search = self
            .checkpoint
            .search
            .as_ref()
            .ok_or("This archive is a population map.")?;
        let anchor = self.anchor.as_ref().unwrap();
        let atlas = self.atlas();
        let sequence = atlas.work.candidates;
        let config = &search.config;
        let seed = config.sample_seed(sequence);
        let (address, origin) = if sequence == 0 {
            (anchor.root.clone(), Origin::Root)
        } else if sequence < config.initial_population || config.method == Method::RandomSearch {
            (
                anchor.sample(config.distribution, seed),
                Origin::Sample {
                    distribution: config.distribution,
                    seed,
                },
            )
        } else {
            let parent_id = match config.method {
                Method::MapElites => {
                    let pick = parent_index(config.search_seed, sequence, atlas.cells.len());
                    &atlas.cells.values().nth(pick).unwrap().elite_id
                }
                Method::StandardEvolution => {
                    let pick = parent_index(config.search_seed, sequence, search.population.len());
                    &search.population[pick]
                }
                Method::RandomSearch => unreachable!("random proposals do not need a parent"),
            };
            let (child, changes) = mutate(
                &atlas.models[parent_id].address,
                &config.mutation(anchor)?,
                u64::from(seed),
            )?;
            if !anchor.mask.accepts(&changes) {
                return Err("Mutation touched a frozen parameter.".into());
            }
            (
                child,
                Origin::Mutation {
                    parent_id: parent_id.clone(),
                    seed,
                },
            )
        };
        if !anchor.mask.same_frozen(&anchor.root, &address) {
            return Err("Candidate differs from the frozen root.".into());
        }
        self.evaluate(address, origin, started);
        Ok(true)
    }

    fn evaluate(&mut self, address: BabelAddress, origin: Origin, started: u64) {
        let atlas = &mut self.checkpoint.atlas;
        let id = address.model_id();
        let calls = self.bank.tasks.len() as u32;
        let work = &mut atlas.work;
        work.candidates += 1;
        work.logical_calls += calls;
        atlas.seen.insert(id.clone());
        if !atlas.models.contains_key(&id) {
            let mind = BabelMind::new(address);
            if self.readout_cache.is_none() {
                work.transformer_calls += calls;
                work.prompt_bytes += self
                    .bank
                    .tasks
                    .iter()
                    .map(|task| task.prompt.len() as u64)
                    .sum::<u64>();
                if self
                    .checkpoint
                    .search
                    .as_ref()
                    .is_some_and(|s| s.config.scope == Scope::OutputOnly)
                {
                    self.readout_cache = Some(self.bank.readout_inputs(&mind));
                }
            }
            let profile = Profile::with_readout(&self.bank, &mind, self.readout_cache.as_deref());
            work.readouts += calls;
            atlas.models.insert(
                id.clone(),
                Model {
                    address: mind.address().clone(),
                    profile,
                    origin: origin.clone(),
                    ordinal: work.candidates,
                    independent: None,
                },
            );
        } else {
            work.duplicate_profiles_reused += 1;
        }
        let previous_elite = atlas.place(&id);
        let mut previous_parent = None;
        let mut pool = &[][..];
        if let Some(search) = &mut self.checkpoint.search {
            if search.config.method == Method::StandardEvolution && !search.population.contains(&id)
            {
                let score = |key: &str| Quality::from_profile(&atlas.models[key].profile);
                let candidate = score(&id);
                let position = search
                    .population
                    .partition_point(|parent| score(parent).rank(parent, candidate, &id).is_gt());
                search.population.insert(position, id.clone());
                if search.population.len() > PARENTS {
                    previous_parent = search.population.pop();
                }
            }
            if atlas.limits.lineage_events > 0 {
                if search.lineage.len() == atlas.limits.lineage_events {
                    search.lineage.pop_front();
                }
                search.lineage.push_back(Event {
                    ordinal: atlas.work.candidates,
                    id: id.clone(),
                    origin,
                });
            }
            pool = &search.population;
        }
        for key in [Some(id), previous_elite, previous_parent]
            .into_iter()
            .flatten()
        {
            if !retained(atlas, pool, &key) {
                atlas.models.remove(&key);
            }
        }
        let estimate = atlas.limits.accounted_bytes(
            self.bank.tasks.len(),
            atlas.models.len(),
            atlas.seen.len(),
        );
        atlas.work.accounted_peak_bytes = atlas.work.accounted_peak_bytes.max(estimate);
        atlas.work.duration_micros += now_micros().saturating_sub(started);
    }
}

fn retained(atlas: &Atlas, population: &[String], id: &str) -> bool {
    population.iter().any(|parent| parent == id)
        || atlas.cells.values().any(|cell| cell.elite_id == id)
}

pub fn parent_index(seed: u32, sequence: u32, count: usize) -> usize {
    let count = count as u64;
    let threshold = count.wrapping_neg() % count;
    let mut draw = ((u64::from(seed) << 32) | u64::from(sequence)) ^ 0x4d41_502d_5041_524e;
    loop {
        let bits = splitmix_finalize(draw);
        if bits >= threshold {
            return (bits % count) as usize;
        }
        draw = draw.wrapping_add(SPLITMIX_GAMMA);
    }
}

fn verify_search(atlas: &Atlas, search: &Search, prompts: usize) -> Result<Anchor, String> {
    let config = &search.config;
    config.validate(atlas.logit_budget / prompts as u32)?;
    let anchor = Anchor::seeded(&config.initialization_seed, config.scope)?;
    let work = &atlas.work;
    let expect_transformers = if config.scope == Scope::OutputOnly && work.readouts > 0 {
        // Each imported segment may rebuild the frozen readout input once.
        work.transformer_calls >= prompts as u32
            && work.transformer_calls.is_multiple_of(prompts as u32)
    } else {
        work.transformer_calls == work.readouts
    };
    let origin_valid = |id: &str, ordinal: u32, origin: &Origin| {
        let sequence = ordinal - 1;
        let expected_seed = config.sample_seed(sequence);
        match origin {
            Origin::Root => sequence == 0 && id == search.root_id,
            Origin::Sample { distribution, seed } => {
                sequence > 0
                    && *seed == expected_seed
                    && *distribution == config.distribution
                    && (sequence < config.initial_population
                        || config.method == Method::RandomSearch)
            }
            Origin::Mutation { parent_id, seed } => {
                sequence >= config.initial_population
                    && config.method != Method::RandomSearch
                    && *seed == expected_seed
                    && atlas.seen.contains(parent_id)
            }
            Origin::Imported { .. } => false,
        }
    };
    if search.version != SEARCH_VERSION
        || search.distribution_version != DISTRIBUTION_VERSION
        || search.mutation_version != MUTATION_VERSION
        || atlas.group != config.method.group()
        || search.root_id != anchor.root.model_id()
        || (work.candidates > 0 && !atlas.seen.contains(&search.root_id))
        || search.mask != anchor.mask.description()
        || search.frozen_checksums != anchor.mask.frozen_checksums(&anchor.root)
        || atlas.models.iter().any(|(id, model)| {
            !anchor.mask.same_frozen(&anchor.root, &model.address)
                || !origin_valid(id, model.ordinal, &model.origin)
        })
        || search.population.len() != config.method.population_capacity().min(atlas.seen.len())
        || search
            .population
            .iter()
            .any(|id| !atlas.models.contains_key(id))
        || search.lineage.len() != atlas.limits.lineage_events.min(work.candidates as usize)
        || search.lineage.iter().enumerate().any(|(i, event)| {
            event.ordinal as usize != work.candidates as usize - search.lineage.len() + 1 + i
                || !atlas.seen.contains(&event.id)
                || !origin_valid(&event.id, event.ordinal, &event.origin)
        })
        || !expect_transformers
    {
        return Err("Invalid search options, mask, budget or lineage in the archive.".into());
    }
    for pair in search.population.windows(2) {
        let left = Quality::from_profile(&atlas.models[&pair[0]].profile);
        let right = Quality::from_profile(&atlas.models[&pair[1]].profile);
        if !left.rank(&pair[0], right, &pair[1]).is_gt() {
            return Err("Evolution population is not in canonical quality order.".into());
        }
    }
    Ok(anchor)
}
