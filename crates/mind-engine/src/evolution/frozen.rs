//! Phase 7.2 settings and the shared untrained starting address.

use crate::EMBEDDING_DIM;
use crate::babel::{BabelAddress, encode_weights};
use crate::guided::frozen_core::{Bank, Benchmark, Condition, Suite};
use crate::guided::parameter_mask::{Description, Mask, MutationSize, Scope, TensorChecksum};
use crate::guided::{FrozenCoreFitness, frozen_core};
use crate::research_weights::{Distribution, MutationConfig, MutationMethod, generate};
use crate::{generate_weights, parse_address};
use serde::{Deserialize, Serialize};

use super::{Config, Method};

pub(super) const ENGINE: &str = "frozen-core-research-engine-v1";
pub(super) const FORMAT: &str = "library-of-minds-frozen-core-experiment-v1";
pub(super) const CHECKPOINT: &str = "library-of-minds-frozen-core-checkpoint-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenCoreConfig {
    pub scope: Scope,
    pub initialization_seed: String,
    pub benchmark: Benchmark,
    #[serde(default)]
    pub mutation_size: MutationSize,
    #[serde(default)]
    pub fitness: FrozenCoreFitness,
    #[serde(default = "enable_cache")]
    pub cache_readout: bool,
}

fn enable_cache() -> bool {
    true
}

impl FrozenCoreConfig {
    pub(super) fn validate(&self, config: &Config) -> Result<(), String> {
        parse_address(&self.initialization_seed).map_err(|e| e.to_string())?;
        if !matches!(config.method, Method::Random | Method::Evolution)
            || config.guided.is_some()
            || config.distribution != Distribution::Uniform
            || config.mutation.method != MutationMethod::Multiple
            || !config.mutation.tensors.is_empty()
        {
            return Err(
                "Use standard evolution or random search with the Phase 7.2 parameter mask.".into(),
            );
        }
        if self.fitness == FrozenCoreFitness::PairExact && self.benchmark != Benchmark::Retrieval {
            return Err("Pair exact fitness requires two-key retrieval.".into());
        }
        Mask::new(self.scope).mutation(&config.mutation, self.mutation_size)?;
        Ok(())
    }

    pub(super) fn cache_enabled(&self) -> bool {
        self.scope == Scope::OutputOnly && self.cache_readout
    }

    pub(super) fn discovery(&self, config: &Config) -> Result<Bank, String> {
        Suite {
            benchmark: self.benchmark,
            split: crate::benchmark::Split::Discovery,
            condition: Condition::Base,
            seed: config.benchmark_seed,
            rounds: config.rounds,
        }
        .bank()
    }
}

pub(crate) struct Anchor {
    pub root: BabelAddress,
    pub mask: Mask,
}

impl Anchor {
    pub(crate) fn new(config: &FrozenCoreConfig) -> Result<Self, String> {
        Self::seeded(&config.initialization_seed, config.scope)
    }

    pub(crate) fn seeded(initialization_seed: &str, scope: Scope) -> Result<Self, String> {
        let seed = parse_address(initialization_seed).map_err(|e| e.to_string())?;
        Ok(Self {
            root: encode_weights(&generate_weights(seed)),
            mask: Mask::new(scope),
        })
    }

    pub(crate) fn sample(&self, distribution: Distribution, seed: u32) -> BabelAddress {
        self.mask
            .project(&self.root, generate(distribution, u64::from(seed)))
    }

    pub(super) fn provenance(&self, winner: Option<&BabelAddress>) -> FrozenCoreRun {
        FrozenCoreRun {
            mask: self.mask.description(),
            root_id: self.root.model_id(),
            root_hex: self.root.to_hex(),
            frozen_before: self.mask.frozen_checksums(&self.root),
            frozen_after: winner.map(|address| self.mask.frozen_checksums(address)),
            assessment: None,
        }
    }
}

pub(super) struct Search {
    pub anchor: Anchor,
    pub bank: Bank,
    pub cache: Option<Vec<[f32; EMBEDDING_DIM]>>,
    pub mutation: MutationConfig,
}

impl Search {
    pub(super) fn new(frozen: &FrozenCoreConfig, config: &Config) -> Result<Self, String> {
        let anchor = Anchor::new(frozen)?;
        let mutation = anchor
            .mask
            .mutation(&config.mutation, frozen.mutation_size)?;
        Ok(Self {
            bank: frozen.discovery(config)?,
            anchor,
            cache: None,
            mutation,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrozenCoreRun {
    pub mask: Description,
    pub root_id: String,
    pub root_hex: String,
    pub frozen_before: Vec<TensorChecksum>,
    pub frozen_after: Option<Vec<TensorChecksum>>,
    pub assessment: Option<frozen_core::Assessment>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenCoreWork {
    pub transformer_calls: u32,
    pub readouts: u32,
    pub cached_readouts: u32,
    pub mutations: u32,
    pub mutated_codes: u64,
    pub mutation_delta_q8: u64,
    pub independent_samples: u32,
    pub sampled_codes_changed: u64,
    pub sample_delta_q8: u64,
}
