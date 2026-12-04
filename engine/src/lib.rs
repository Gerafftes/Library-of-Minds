//! Deterministic FP32 byte Transformer used by Library of Minds.

mod address;
pub mod babel;
mod export;
mod inference;
mod model;
mod rng;
pub mod search;
mod tokenizer;
mod weights;

#[cfg(target_arch = "wasm32")]
mod wasm;

pub use address::{AddressError, parse_address, random_address};
pub use export::{CheckpointError, export_model, import_model};
pub use inference::ContextError;
pub use model::{
    BLOCKS, CONTEXT_LENGTH, EMBEDDING_DIM, FEEDFORWARD_DIM, HEADS, MatrixInfo, Mind,
    ModelStatistics, PARAMETER_COUNT, VOCAB_SIZE, WeightMatrix, create_model,
};
pub use weights::{Weights, generate_weights};

pub const ADDRESS_VERSION: &str = "v1";
