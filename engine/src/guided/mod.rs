//! Guided discovery and explicitly labelled reference experiments.
pub(crate) mod adaptive_mutation;
mod fitness;
pub mod reference;
pub mod sensitivity;

pub(crate) use fitness::score;
pub use fitness::{Fitness, GuidedConfig, ReferenceOrigin, VERSION as FITNESS_VERSION};
