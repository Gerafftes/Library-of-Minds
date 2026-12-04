use std::collections::HashMap;
use std::fmt;

use safetensors::tensor::{SafeTensorError, TensorView, serialize};
use safetensors::{Dtype, SafeTensors};

use crate::weights::{SPECS, le_bytes};
use crate::{ADDRESS_VERSION, Mind, PARAMETER_COUNT, create_model, parse_address};

const MAX_CHECKPOINT_BYTES: usize = PARAMETER_COUNT * size_of::<f32>() + 64 * 1024;

#[derive(Debug)]
pub enum CheckpointError {
    Format(SafeTensorError),
    Identity,
}

impl From<SafeTensorError> for CheckpointError {
    fn from(error: SafeTensorError) -> Self {
        Self::Format(error)
    }
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(error) => write!(formatter, "Invalid Safetensors checkpoint: {error}"),
            Self::Identity => formatter
                .write_str("Checkpoint must contain the original v1 weights for its address."),
        }
    }
}

impl std::error::Error for CheckpointError {}

pub fn export_model(mind: &Mind) -> Result<Vec<u8>, CheckpointError> {
    let metadata = HashMap::from([
        ("address".into(), mind.address().to_string()),
        ("address_version".into(), ADDRESS_VERSION.into()),
        ("sha256".into(), mind.hash_weights().into()),
    ]);
    let data: Vec<_> = mind
        .weights
        .0
        .iter()
        .map(|values| le_bytes(values))
        .collect();
    let tensors = SPECS
        .iter()
        .zip(&data)
        .map(|(spec, bytes)| {
            Ok((
                spec.name,
                TensorView::new(Dtype::F32, spec.shape.to_vec(), bytes)?,
            ))
        })
        .collect::<Result<Vec<_>, SafeTensorError>>()?;
    Ok(serialize(tensors, Some(metadata))?)
}

pub fn import_model(bytes: &[u8]) -> Result<Mind, CheckpointError> {
    if bytes.len() > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Identity);
    }
    let (_, header) = SafeTensors::read_metadata(bytes)?;
    let metadata = header
        .metadata()
        .as_ref()
        .ok_or(CheckpointError::Identity)?;
    if metadata
        .get("address_version")
        .is_some_and(|version| version != ADDRESS_VERSION)
    {
        return Err(CheckpointError::Identity);
    }
    let address = metadata
        .get("address")
        .and_then(|value| parse_address(value).ok())
        .ok_or(CheckpointError::Identity)?;
    let mind = create_model(address);
    if metadata.get("sha256").map(String::as_str) != Some(mind.hash_weights()) {
        return Err(CheckpointError::Identity);
    }

    let checkpoint = SafeTensors::deserialize(bytes)?;
    if checkpoint.len() != SPECS.len() {
        return Err(CheckpointError::Identity);
    }
    for (spec, values) in SPECS.iter().zip(&mind.weights.0) {
        let tensor = checkpoint.tensor(spec.name)?;
        if tensor.dtype() != Dtype::F32
            || tensor.shape() != spec.shape
            || values
                .iter()
                .zip(tensor.data().chunks_exact(4))
                .any(|(value, bytes)| value.to_le_bytes() != bytes)
        {
            return Err(CheckpointError::Identity);
        }
    }
    Ok(mind)
}
