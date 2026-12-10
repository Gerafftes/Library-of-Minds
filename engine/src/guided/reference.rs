use safetensors::{Dtype, SafeTensors};
use serde::Serialize;

use crate::babel::{
    BabelAddress, TensorConversionStatistics, encode_weights, tensor_conversion_statistics,
};
use crate::benchmark::{Family, v2};
use crate::weights::{SPECS, Weights};
use crate::{PARAMETER_COUNT, VOCAB_SIZE, inference};

pub const FORMAT: &str = "library-of-minds-reference-fp32-v1";
pub const MAX_FILE_BYTES: usize = PARAMETER_COUNT * size_of::<f32>() + 64 * 1024;

#[derive(Debug, Serialize)]
pub struct Provenance {
    pub family: Option<Family>,
    pub stage: String,
    pub fp32_weight_hash: String,
}

pub struct Reference {
    weights: Weights,
    pub provenance: Provenance,
}

impl Reference {
    pub fn from_safetensors(file: &[u8]) -> Result<Self, String> {
        Self::read_safetensors(file, false)
    }

    fn read_safetensors(file: &[u8], no_core: bool) -> Result<Self, String> {
        if file.len() > MAX_FILE_BYTES {
            return Err("Reference checkpoint exceeds the file limit.".into());
        }
        let (_, header) = SafeTensors::read_metadata(file).map_err(|e| e.to_string())?;
        let meta = header
            .metadata()
            .as_ref()
            .ok_or("Missing reference metadata.")?;
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            return Err("Choose a versioned FP32 reference checkpoint.".into());
        }
        let stage = meta.get("stage").ok_or("Missing reference stage.")?;
        if no_core != (stage == "trained-no-core") {
            return Err("The No-Core control requires its experimental inference path.".into());
        }
        let family = match stage.as_str() {
            "untrained" if meta.get("family").is_some_and(|f| f == "baseline") => None,
            "trained" | "qat" | "trained-no-core" => {
                let name = meta.get("family").ok_or("Missing reference family.")?;
                let family = serde_json::from_value(serde_json::Value::String(name.clone()))
                    .map_err(|_| "Unknown reference family.")?;
                if !v2::FAMILIES.contains(&family) {
                    return Err("Unsupported reference family.".into());
                }
                Some(family)
            }
            _ => return Err("Unknown FP32 reference stage.".into()),
        };
        let checkpoint = SafeTensors::deserialize(file).map_err(|e| e.to_string())?;
        if checkpoint.len() != SPECS.len() {
            return Err("Wrong reference architecture.".into());
        }
        let mut weights = Weights(std::array::from_fn(|_| Vec::new()));
        for (tensor, spec) in weights.0.iter_mut().zip(SPECS) {
            let view = checkpoint.tensor(spec.name).map_err(|e| e.to_string())?;
            if view.dtype() != Dtype::F32 || view.shape() != spec.shape {
                return Err(format!("Unexpected shape or type for {}.", spec.name));
            }
            for bytes in view.data().chunks_exact(4) {
                let value = f32::from_le_bytes(bytes.try_into().unwrap());
                if !value.is_finite() {
                    return Err(format!("Non-finite reference weight in {}.", spec.name));
                }
                tensor.push(value);
            }
        }
        let fp32_weight_hash = weights.hash_weights();
        if meta.get("sha256") != Some(&fp32_weight_hash) {
            return Err("FP32 reference weight checksum mismatch.".into());
        }
        let stage = stage.clone();
        Ok(Self {
            weights,
            provenance: Provenance {
                family,
                stage,
                fp32_weight_hash,
            },
        })
    }

    pub fn q8(&self) -> BabelAddress {
        encode_weights(&self.weights)
    }

    pub fn q8_with_tensor_statistics(&self) -> (BabelAddress, Vec<TensorConversionStatistics>) {
        let address = self.q8();
        let statistics = tensor_conversion_statistics(&self.weights, &address);
        (address, statistics)
    }

    pub fn assess(&self, suite: v2::Suite, comparisons: u32) -> Result<v2::ResultV2, String> {
        v2::assess_weights(
            &self.weights,
            &format!("fp32:{}", self.provenance.fp32_weight_hash),
            suite,
            comparisons,
        )
    }

    pub fn forward(&self, tokens: &[u8]) -> Result<Vec<[f32; VOCAB_SIZE]>, crate::ContextError> {
        inference::forward(&self.weights, tokens)
    }

    pub fn generate(&self, prompt: &str, max_bytes: usize) -> Vec<u8> {
        inference::generate_text(&self.weights, prompt, max_bytes, false)
    }
}

/// A Phase 7.1 control that retains the embeddings and final LayerNorm/readout.
#[cfg(not(target_arch = "wasm32"))]
pub struct NoCoreControl(Reference);

#[cfg(not(target_arch = "wasm32"))]
impl NoCoreControl {
    pub fn from_safetensors(file: &[u8]) -> Result<Self, String> {
        Reference::read_safetensors(file, true).map(Self)
    }

    pub fn provenance(&self) -> &Provenance {
        &self.0.provenance
    }

    pub fn next_logits(&self, tokens: &[u8]) -> Result<[f32; VOCAB_SIZE], crate::ContextError> {
        inference::no_core_logits(&self.0.weights, tokens)
    }
}
