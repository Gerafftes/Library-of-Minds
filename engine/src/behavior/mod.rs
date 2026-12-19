//! Shared native and browser profiling, atlas and quality-diversity search.

mod atlas;
mod profile;
mod search;

#[cfg(not(target_arch = "wasm32"))]
pub mod experiment;
#[cfg(not(target_arch = "wasm32"))]
pub mod final_eval;

pub use atlas::{
    ARCHIVE_VERSION, Atlas, Cell, Group, Independent, Limits, Model, Origin, Quality, Stats, Work,
    cell_index,
};
pub use profile::{Profile, VERSION as PROFILE_VERSION, greedy_output_diversity};
pub use search::{Config, Method, Run, parent_index};
