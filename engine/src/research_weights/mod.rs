//! Versioned Q8 sampling, signed mutation, and descriptive weight statistics.

mod generation;
pub mod landscape;
mod mutation;
mod statistics;

use std::ops::Range;
use std::sync::OnceLock;

use serde::Serialize;

use crate::weights::{EMBEDDING_TENSORS, SPECS};

pub use generation::{DISTRIBUTION_VERSION, Distribution, generate};
pub(crate) use mutation::try_mutate;
pub use mutation::{
    Change, MUTATION_VERSION, MutationConfig, MutationMethod, ProjectionAudit, mutate,
    mutate_audited, mutate_subset,
};
pub use statistics::{
    LayerStatistics, TensorStatistics, WeightStatistics, WeightSummary, statistics,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorGroup {
    Embedding,
    Attention,
    FeedForward,
    LayerNorm,
    Readout,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct TensorInfo {
    pub name: &'static str,
    pub shape: &'static [usize],
    pub start: usize,
    pub count: usize,
    pub layer: &'static str,
    pub group: TensorGroup,
    pub is_bias: bool,
}

impl TensorInfo {
    fn range(&self) -> Range<usize> {
        self.start..self.start + self.count
    }
}

/// Canonical tensor order and offsets used by complete Babel addresses.
pub fn tensor_catalog() -> &'static [TensorInfo] {
    static CATALOG: OnceLock<Vec<TensorInfo>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut start = 0;
        SPECS
            .iter()
            .enumerate()
            .map(|(index, spec)| {
                let name = spec.name;
                let group = if index < EMBEDDING_TENSORS {
                    TensorGroup::Embedding
                } else if name.contains(".self_attn.") {
                    TensorGroup::Attention
                } else if name.contains(".linear") {
                    TensorGroup::FeedForward
                } else if name.contains(".norm") {
                    TensorGroup::LayerNorm
                } else {
                    TensorGroup::Readout
                };
                let layer = if let Some(after_prefix) = name.strip_prefix("blocks.layers.") {
                    let (number, _) = after_prefix.split_once('.').expect("canonical block name");
                    &name[.."blocks.layers.".len() + number.len()]
                } else if group == TensorGroup::Embedding {
                    "embeddings"
                } else {
                    "readout"
                };
                let count = spec.shape.iter().product();
                let tensor = TensorInfo {
                    name,
                    shape: spec.shape,
                    start,
                    count,
                    layer,
                    group,
                    is_bias: name.ends_with("bias"),
                };
                start += count;
                tensor
            })
            .collect()
    })
}
