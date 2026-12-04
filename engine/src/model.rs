use serde::Serialize;
use std::sync::OnceLock;

use crate::weights::SPECS;
use crate::{Weights, generate_weights};

pub const BLOCKS: usize = 2;
pub const HEADS: usize = 4;
pub const EMBEDDING_DIM: usize = 64;
pub const FEEDFORWARD_DIM: usize = 128;
pub const CONTEXT_LENGTH: usize = 128;
pub const VOCAB_SIZE: usize = 256;
pub const PARAMETER_COUNT: usize = 108_288;

pub struct Mind {
    address: u64,
    pub(crate) weights: Weights,
    hash: OnceLock<String>,
}

#[derive(Serialize)]
pub struct MatrixInfo {
    pub name: &'static str,
    pub rows: usize,
    pub columns: usize,
}

pub struct WeightMatrix<'model> {
    pub info: MatrixInfo,
    pub values: &'model [f32],
}

#[derive(Serialize)]
pub struct ModelStatistics<'model> {
    pub address: String,
    pub weight_hash: &'model str,
    pub parameter_count: usize,
    pub blocks: usize,
    pub heads: usize,
    pub embedding_dim: usize,
    pub feedforward_dim: usize,
    pub context_length: usize,
    pub vocabulary_size: usize,
    pub matrices: Vec<MatrixInfo>,
}

pub fn create_model(address: u64) -> Mind {
    Mind {
        address,
        weights: generate_weights(address),
        hash: OnceLock::new(),
    }
}

impl Mind {
    pub(crate) fn regenerate(&mut self, address: u64) {
        self.weights.regenerate(address);
        self.address = address;
        self.hash = OnceLock::new();
    }

    pub fn address(&self) -> u64 {
        self.address
    }

    pub fn hash_weights(&self) -> &str {
        self.hash.get_or_init(|| self.weights.hash_weights())
    }

    pub fn get_model_statistics(&self) -> ModelStatistics<'_> {
        ModelStatistics {
            address: self.address.to_string(),
            weight_hash: self.hash_weights(),
            parameter_count: self.weights.0.iter().map(Vec::len).sum(),
            blocks: BLOCKS,
            heads: HEADS,
            embedding_dim: EMBEDDING_DIM,
            feedforward_dim: FEEDFORWARD_DIM,
            context_length: CONTEXT_LENGTH,
            vocabulary_size: VOCAB_SIZE,
            matrices: matrix_infos(),
        }
    }

    pub fn get_weight_matrix(&self, name: &str) -> Option<WeightMatrix<'_>> {
        weight_matrix(&self.weights, name)
    }
}

pub(crate) fn matrix_infos() -> Vec<MatrixInfo> {
    SPECS
        .iter()
        .filter_map(|spec| matrix_info(spec.name, spec.shape))
        .collect()
}

pub(crate) fn weight_matrix<'model>(
    weights: &'model Weights,
    name: &str,
) -> Option<WeightMatrix<'model>> {
    let (index, spec) = SPECS
        .iter()
        .enumerate()
        .find(|(_, spec)| spec.name == name)?;
    Some(WeightMatrix {
        info: matrix_info(spec.name, spec.shape)?,
        values: &weights.0[index],
    })
}

fn matrix_info(name: &'static str, shape: &[usize]) -> Option<MatrixInfo> {
    let &[rows, columns] = shape else { return None };
    Some(MatrixInfo {
        name,
        rows,
        columns,
    })
}
