//! Guided discovery and explicitly labelled reference experiments.
pub(crate) mod adaptive_mutation;
pub mod answer_metrics;
mod fitness;
pub mod frozen_core;
pub mod parameter_mask;
pub mod reference;
pub mod sensitivity;

pub(crate) use fitness::score;
pub use fitness::{
    FROZEN_CORE_VERSION as FROZEN_CORE_FITNESS_VERSION, Fitness, FrozenCoreFitness, GuidedConfig,
    ReferenceOrigin, VERSION as FITNESS_VERSION,
};
