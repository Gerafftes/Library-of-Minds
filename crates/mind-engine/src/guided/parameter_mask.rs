//! Mutation scopes derived from the canonical Q8 tensor catalogue.

use std::ops::Range;

use crate::babel::{ADDRESS_BYTES, BabelAddress};
use crate::research_weights::{Change, MutationConfig, TensorInfo, tensor_catalog};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const VERSION: &str = "frozen-core-parameter-mask-v1";

const EMBEDDINGS: [&str; 2] = ["token_embedding.weight", "position_embedding.weight"];
const HEAD: [&str; 2] = ["byte_head.weight", "byte_head.bias"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    #[default]
    FullModel,
    FrozenCore,
    OutputOnly,
}

impl Scope {
    fn includes(self, name: &str) -> bool {
        self == Self::FullModel
            || HEAD.contains(&name)
            || (self == Self::FrozenCore && EMBEDDINGS.contains(&name))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum MutationSize {
    #[default]
    Relative,
    Absolute {
        count: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorChecksum {
    pub tensor: String,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Description {
    pub version: String,
    pub scope: Scope,
    pub mutable_parameters: usize,
    pub frozen_parameters: usize,
    pub mutable_tensors: Vec<String>,
    pub frozen_tensors: Vec<String>,
}

pub struct Mask {
    scope: Scope,
    mutable: Vec<&'static TensorInfo>,
    frozen: Vec<&'static TensorInfo>,
    mutable_ranges: Vec<Range<usize>>,
    frozen_ranges: Vec<Range<usize>>,
    count: usize,
}

fn ranges(tensors: &[&TensorInfo]) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for t in tensors {
        let end = t.start + t.count;
        if let Some(last) = ranges.last_mut().filter(|last| last.end == t.start) {
            last.end = end;
        } else {
            ranges.push(t.start..end);
        }
    }
    ranges
}

impl Mask {
    pub fn new(scope: Scope) -> Self {
        let (mutable, frozen): (Vec<_>, Vec<_>) = tensor_catalog()
            .iter()
            .partition(|t| scope.includes(t.name));
        Self {
            scope,
            mutable_ranges: ranges(&mutable),
            frozen_ranges: ranges(&frozen),
            count: mutable.iter().map(|t| t.count).sum(),
            mutable,
            frozen,
        }
    }

    pub fn description(&self) -> Description {
        let names = |tensors: &[&TensorInfo]| tensors.iter().map(|t| t.name.to_owned()).collect();
        Description {
            version: VERSION.into(),
            scope: self.scope,
            mutable_parameters: self.count,
            frozen_parameters: ADDRESS_BYTES - self.count,
            mutable_tensors: names(&self.mutable),
            frozen_tensors: names(&self.frozen),
        }
    }

    pub fn mutable_ranges(&self) -> &[Range<usize>] {
        &self.mutable_ranges
    }

    pub(crate) fn mutation_count(&self, mutation: &MutationConfig) -> usize {
        ((self.count as f64 * mutation.rate).round() as usize)
            .max(1)
            .min(mutation.max_changes)
    }

    pub fn frozen_checksums(&self, address: &BabelAddress) -> Vec<TensorChecksum> {
        self.frozen
            .iter()
            .map(|tensor| TensorChecksum {
                tensor: tensor.name.into(),
                sha256: format!(
                    "{:x}",
                    Sha256::digest(&address.as_bytes()[tensor.start..tensor.start + tensor.count])
                ),
            })
            .collect()
    }

    pub fn same_frozen(&self, anchor: &BabelAddress, child: &BabelAddress) -> bool {
        self.frozen_ranges
            .iter()
            .all(|range| anchor.as_bytes()[range.clone()] == child.as_bytes()[range.clone()])
    }

    pub fn project(&self, anchor: &BabelAddress, mut candidate: BabelAddress) -> BabelAddress {
        for range in &self.frozen_ranges {
            candidate.as_mut_bytes()[range.clone()]
                .copy_from_slice(&anchor.as_bytes()[range.clone()]);
        }
        candidate
    }

    pub(crate) fn mutation(
        &self,
        base: &MutationConfig,
        size: MutationSize,
    ) -> Result<MutationConfig, String> {
        let mut mutation = base.clone();
        if self.scope != Scope::FullModel {
            mutation.tensors = self.mutable.iter().map(|t| t.name.to_owned()).collect();
        }
        if let MutationSize::Absolute { count } = size {
            if count == 0 || count > self.count || count > base.max_changes {
                return Err(
                    "The absolute mutation size exceeds its parameter range or limit.".into(),
                );
            }
            mutation.rate = count as f64 / self.count as f64;
            mutation.max_changes = count;
        }
        Ok(mutation)
    }

    pub(crate) fn accepts(&self, changes: &[Change]) -> bool {
        changes
            .iter()
            .all(|c| self.mutable_ranges.iter().any(|r| r.contains(&c.index)))
    }

    pub(crate) fn sample_distance(
        &self,
        root: &BabelAddress,
        address: &BabelAddress,
    ) -> (u64, u64) {
        let mut edits = 0;
        let mut magnitude = 0;
        for range in &self.mutable_ranges {
            for (&a, &b) in root.as_bytes()[range.clone()]
                .iter()
                .zip(&address.as_bytes()[range.clone()])
            {
                let delta = u64::from((a as i8).abs_diff(b as i8));
                edits += u64::from(delta > 0);
                magnitude += delta;
            }
        }
        (edits, magnitude)
    }
}
