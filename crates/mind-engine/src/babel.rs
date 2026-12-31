//! Complete Babel addresses contain every quantized transformer parameter.

use std::fmt;
use std::sync::OnceLock;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::inference::{self, DecodeContext};
use crate::model::{matrix_infos, weight_matrix};
use crate::rng::{SPLITMIX_GAMMA, splitmix_finalize};
use crate::weights::{EMBEDDING_TENSORS, SPECS, TensorSpec};
use crate::{
    ContextError, MatrixInfo, Mind, PARAMETER_COUNT, VOCAB_SIZE, WeightMatrix, Weights,
    create_model,
};

pub const ADDRESS_VERSION: &str = "babel-q8-v1";
pub const ADDRESS_BYTES: usize = 108_288;
pub const FILE_MAGIC: &[u8; 16] = b"LOM-BABEL-Q8-V1\0";
const CHECKSUM_BYTES: usize = 32;
pub const FILE_BYTES: usize = FILE_MAGIC.len() + ADDRESS_BYTES + CHECKSUM_BYTES;
pub const RANDOM_SAMPLER_VERSION: &str = "babel-splitmix64-v1";
pub const SEQUENTIAL_SAMPLER_VERSION: &str = "babel-sequential-le-v1";

const fn element_count(spec: TensorSpec) -> usize {
    match *spec.shape {
        [rows, columns] => rows * columns,
        [size] => size,
        _ => unreachable!(),
    }
}

const _: () = {
    let mut total = 0;
    let mut index = 0;
    while index < SPECS.len() {
        total += element_count(SPECS[index]);
        index += 1;
    }
    assert!(total == ADDRESS_BYTES);
    assert!(PARAMETER_COUNT == ADDRESS_BYTES);
    assert!(ADDRESS_BYTES.is_multiple_of(size_of::<u64>()));
};

pub(crate) fn scale(index: usize, spec: TensorSpec) -> f32 {
    if index < EMBEDDING_TENSORS {
        1.0 / 1024.0
    } else if spec.shape.len() == 1 && spec.name.ends_with(".weight") {
        1.0 / 64.0
    } else {
        1.0 / 256.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BabelError {
    AddressLength,
    Hex,
    FileLength,
    FileMagic,
    Checksum,
}

impl fmt::Display for BabelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AddressLength => write!(
                formatter,
                "A Babel address must contain {ADDRESS_BYTES} bytes."
            ),
            Self::Hex => write!(
                formatter,
                "A Babel hex address must contain {} hexadecimal digits.",
                ADDRESS_BYTES * 2
            ),
            Self::FileLength => write!(formatter, "A Babel file must contain {FILE_BYTES} bytes."),
            Self::FileMagic => formatter.write_str("Invalid Babel file header or address version."),
            Self::Checksum => {
                formatter.write_str("Babel file checksum does not match the address.")
            }
        }
    }
}

impl std::error::Error for BabelError {}

#[derive(Clone, PartialEq, Eq)]
pub struct BabelAddress(Box<[u8]>);

impl fmt::Debug for BabelAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("BabelAddress")
            .field(&self.preview())
            .finish()
    }
}

impl BabelAddress {
    pub(crate) fn zero() -> Self {
        Self(vec![0; ADDRESS_BYTES].into_boxed_slice())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BabelError> {
        if bytes.len() != ADDRESS_BYTES {
            return Err(BabelError::AddressLength);
        }
        Ok(Self(bytes.into()))
    }

    pub fn from_file(file: &[u8]) -> Result<Self, BabelError> {
        if file.len() != FILE_BYTES {
            return Err(BabelError::FileLength);
        }
        if !file.starts_with(FILE_MAGIC) {
            return Err(BabelError::FileMagic);
        }
        let payload = &file[FILE_MAGIC.len()..FILE_BYTES - CHECKSUM_BYTES];
        if address_digest(payload)[..] != file[FILE_BYTES - CHECKSUM_BYTES..] {
            return Err(BabelError::Checksum);
        }
        Self::from_bytes(payload)
    }

    pub fn from_hex(hex: &str) -> Result<Self, BabelError> {
        let hex = hex.trim().as_bytes();
        if hex.len() != ADDRESS_BYTES * 2 {
            return Err(BabelError::Hex);
        }
        let mut address = Self::zero();
        for (byte, digits) in address.0.iter_mut().zip(hex.chunks_exact(2)) {
            let high = char::from(digits[0]).to_digit(16).ok_or(BabelError::Hex)?;
            let low = char::from(digits[1]).to_digit(16).ok_or(BabelError::Hex)?;
            *byte = ((high << 4) | low) as u8;
        }
        Ok(address)
    }

    pub fn random() -> Result<Self, getrandom::Error> {
        let mut address = Self::zero();
        getrandom::fill(&mut address.0)?;
        Ok(address)
    }

    /// Sample a full-width address at a zero-based reproducible position.
    pub fn seeded(seed: u64, index: u32) -> Self {
        let mut address = Self::zero();
        address.fill_seeded(seed, index);
        address
    }

    pub(crate) fn fill_seeded(&mut self, seed: u64, index: u32) {
        let words = (ADDRESS_BYTES / size_of::<u64>()) as u64;
        let mut state = seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(u64::from(index) * words));
        for bytes in self.0.chunks_exact_mut(size_of::<u64>()) {
            state = state.wrapping_add(SPLITMIX_GAMMA);
            bytes.copy_from_slice(&splitmix_finalize(state).to_le_bytes());
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn as_mut_bytes(&mut self) -> &mut [u8] {
        &mut self.0
    }

    pub fn to_file(&self) -> Vec<u8> {
        let mut file = Vec::with_capacity(FILE_BYTES);
        file.extend_from_slice(FILE_MAGIC);
        file.extend_from_slice(&self.0);
        file.extend_from_slice(&address_digest(&self.0));
        file
    }

    pub fn to_hex(&self) -> String {
        hex_bytes(&self.0)
    }

    pub fn model_id(&self) -> String {
        hex_bytes(&address_digest(&self.0))
    }

    pub fn preview(&self) -> String {
        format!(
            "{}…{}",
            hex_bytes(&self.0[..8]),
            hex_bytes(&self.0[ADDRESS_BYTES - 8..])
        )
    }

    /// Increment the little-endian address. Returns false on wrap to zero.
    pub fn increment(&mut self) -> bool {
        for byte in &mut self.0 {
            let (incremented, carry) = byte.overflowing_add(1);
            *byte = incremented;
            if !carry {
                return true;
            }
        }
        false
    }

    /// Decrement the little-endian address. Returns false on wrap to the maximum.
    pub fn decrement(&mut self) -> bool {
        for byte in &mut self.0 {
            let (decremented, borrow) = byte.overflowing_sub(1);
            *byte = decremented;
            if !borrow {
                return true;
            }
        }
        false
    }

    pub(crate) fn is_max(&self) -> bool {
        self.0.iter().rev().all(|&byte| byte == u8::MAX)
    }

    /// Buckets are ordered by signed value, from -128 through +127.
    pub fn histogram(&self) -> [u32; 256] {
        let mut buckets = [0; 256];
        for &byte in &self.0 {
            buckets[usize::from(byte ^ 0x80)] += 1;
        }
        buckets
    }

    pub(crate) fn decode_into(&self, weights: &mut Weights) {
        let mut bytes = self.as_bytes();
        for (index, (spec, values)) in SPECS.into_iter().zip(&mut weights.0).enumerate() {
            let (codes, rest) = bytes.split_at(element_count(spec));
            bytes = rest;
            let scale = scale(index, spec);
            values.clear();
            values.extend(codes.iter().map(|&code| f32::from(code as i8) * scale));
        }
    }

    pub(crate) fn decode(&self) -> Weights {
        let mut weights = Weights(std::array::from_fn(|_| Vec::new()));
        self.decode_into(&mut weights);
        weights
    }
}

fn address_digest(bytes: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let mut digest = Sha256::new();
    digest.update(FILE_MAGIC);
    digest.update(bytes);
    digest.finalize().into()
}

fn hex_bytes(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        hex.push(char::from(DIGITS[usize::from(byte >> 4)]));
        hex.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    hex
}

#[derive(Clone, Debug, Serialize)]
pub struct ConversionStatistics {
    pub source_address: String,
    pub mae: f64,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub saturated: usize,
}

#[derive(Debug, Serialize)]
pub struct TensorConversionStatistics {
    pub name: &'static str,
    pub offset: usize,
    pub elements: usize,
    pub scale: f32,
    pub mae: f64,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub saturated: usize,
}

#[derive(Debug, Serialize)]
pub struct BabelComparison {
    pub original_bytes: Vec<u8>,
    pub converted_bytes: Vec<u8>,
    pub matching_prefix_bytes: usize,
    pub matching_bytes: usize,
    pub logit_mae: f64,
    pub logit_rmse: f64,
    pub logit_max_abs_error: f64,
}

#[derive(Default)]
struct ErrorSums {
    absolute: f64,
    squared: f64,
    maximum: f64,
}

impl ErrorSums {
    fn add(&mut self, original: f32, decoded: f32) {
        let error = (f64::from(original) - f64::from(decoded)).abs();
        self.absolute += error;
        self.squared += error * error;
        self.maximum = self.maximum.max(error);
    }
}

/// Quantize all weights in canonical tensor order.
pub fn encode_weights(weights: &Weights) -> BabelAddress {
    quantize(weights).0
}

/// Decode all signed codes into the engine's floating-point weights.
pub fn decode_address(address: &BabelAddress) -> Weights {
    address.decode()
}

pub(crate) fn tensor_conversion_statistics(
    weights: &Weights,
    address: &BabelAddress,
) -> Vec<TensorConversionStatistics> {
    let mut offset = 0;
    SPECS
        .into_iter()
        .zip(&weights.0)
        .enumerate()
        .map(|(index, (spec, values))| {
            let elements = values.len();
            let scale = scale(index, spec);
            let mut errors = ErrorSums::default();
            let mut saturated = 0;
            let codes = &address.as_bytes()[offset..offset + elements];
            for (&value, &code) in values.iter().zip(codes) {
                saturated += usize::from(quantize_value(value, scale).1);
                errors.add(value, f32::from(code as i8) * scale);
            }
            let stats = TensorConversionStatistics {
                name: spec.name,
                offset,
                elements,
                scale,
                mae: errors.absolute / elements as f64,
                rmse: (errors.squared / elements as f64).sqrt(),
                max_abs_error: errors.maximum,
                saturated,
            };
            offset += elements;
            stats
        })
        .collect()
}

pub(crate) fn quantize_value(value: f32, scale: f32) -> (i8, bool) {
    let rounded = (value / scale).round_ties_even();
    let clamped = rounded.clamp(f32::from(i8::MIN), f32::from(i8::MAX));
    (clamped as i8, rounded != clamped)
}

fn quantize(weights: &Weights) -> (BabelAddress, ErrorSums, usize) {
    let mut address = BabelAddress::zero();
    let mut codes = address.0.iter_mut();
    let mut errors = ErrorSums::default();
    let mut saturated = 0;
    for (index, (spec, values)) in SPECS.into_iter().zip(&weights.0).enumerate() {
        let scale = scale(index, spec);
        for (&value, code) in values.iter().zip(codes.by_ref()) {
            let (quantized, clipped) = quantize_value(value, scale);
            saturated += usize::from(clipped);
            errors.add(value, f32::from(quantized) * scale);
            *code = quantized as u8;
        }
    }
    (address, errors, saturated)
}

#[derive(Serialize)]
pub struct BabelMetadata<'model> {
    pub address_version: &'static str,
    pub model_id: &'model str,
    pub weight_hash: &'model str,
    pub address_bytes: usize,
    pub parameter_count: usize,
    pub address_preview: String,
    pub matrices: Vec<MatrixInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversion: Option<&'model ConversionStatistics>,
}

pub struct BabelMind {
    address: BabelAddress,
    pub(crate) weights: Weights,
    model_id: OnceLock<String>,
    weight_hash: OnceLock<String>,
    conversion: Option<(u64, ConversionStatistics)>,
}

impl BabelMind {
    pub fn new(address: BabelAddress) -> Self {
        Self {
            weights: address.decode(),
            address,
            model_id: OnceLock::new(),
            weight_hash: OnceLock::new(),
            conversion: None,
        }
    }

    pub fn convert_v1(mind: &Mind) -> Self {
        let (address, errors, saturated) = quantize(&mind.weights);
        let mut converted = Self::new(address);
        converted.conversion = Some((
            mind.address(),
            ConversionStatistics {
                source_address: mind.address().to_string(),
                mae: errors.absolute / PARAMETER_COUNT as f64,
                rmse: (errors.squared / PARAMETER_COUNT as f64).sqrt(),
                max_abs_error: errors.maximum,
                saturated,
            },
        ));
        converted
    }

    pub fn address(&self) -> &BabelAddress {
        &self.address
    }

    pub fn model_id(&self) -> &str {
        self.model_id.get_or_init(|| self.address.model_id())
    }

    pub fn hash_weights(&self) -> &str {
        self.weight_hash.get_or_init(|| self.weights.hash_weights())
    }

    pub fn metadata(&self) -> BabelMetadata<'_> {
        BabelMetadata {
            address_version: ADDRESS_VERSION,
            model_id: self.model_id(),
            weight_hash: self.hash_weights(),
            address_bytes: ADDRESS_BYTES,
            parameter_count: PARAMETER_COUNT,
            address_preview: self.address.preview(),
            matrices: matrix_infos(),
            conversion: self.conversion.as_ref().map(|(_, statistics)| statistics),
        }
    }

    pub fn next(&mut self) {
        self.address.increment();
        self.refresh_weights();
    }

    pub fn previous(&mut self) {
        self.address.decrement();
        self.refresh_weights();
    }

    pub(crate) fn replace_address(&mut self, address: BabelAddress) {
        self.address = address;
        self.refresh_weights();
    }

    fn refresh_weights(&mut self) {
        self.address.decode_into(&mut self.weights);
        self.model_id = OnceLock::new();
        self.weight_hash = OnceLock::new();
        self.conversion = None;
    }

    pub fn get_weight_matrix(&self, name: &str) -> Option<WeightMatrix<'_>> {
        weight_matrix(&self.weights, name)
    }

    pub fn get_q8_matrix(&self, name: &str) -> Option<Vec<i8>> {
        let mut bytes = self.address.as_bytes();
        for spec in SPECS {
            let (codes, rest) = bytes.split_at(element_count(spec));
            if spec.name == name && spec.shape.len() == 2 {
                return Some(codes.iter().map(|&code| code as i8).collect());
            }
            bytes = rest;
        }
        None
    }

    pub fn forward(&self, tokens: &[u8]) -> Result<Vec<[f32; VOCAB_SIZE]>, ContextError> {
        inference::forward(&self.weights, tokens)
    }

    pub fn generate_text(&self, prompt: &str, max_bytes: usize, valid_utf8: bool) -> Vec<u8> {
        inference::generate_text(&self.weights, prompt, max_bytes, valid_utf8)
    }

    /// Compare initial prompt logits and unconstrained greedy output against the source v1 mind.
    pub fn compare_v1(&self, prompt: &str, max_bytes: usize) -> Option<BabelComparison> {
        let (source, _) = self.conversion.as_ref()?;
        let original = create_model(*source);
        let mut context = DecodeContext::new();
        context.start(prompt);
        let original_logits = context.logits(&original.weights);
        context.start(prompt);
        let converted_logits = context.logits(&self.weights);
        let mut errors = ErrorSums::default();
        for (original, converted) in original_logits.into_iter().zip(converted_logits) {
            errors.add(original, converted);
        }

        let original_bytes = original.generate_text(prompt, max_bytes, false);
        let converted_bytes = self.generate_text(prompt, max_bytes, false);
        let pairs = original_bytes.iter().zip(&converted_bytes);
        Some(BabelComparison {
            matching_prefix_bytes: pairs.clone().take_while(|(a, b)| a == b).count(),
            matching_bytes: pairs.filter(|(a, b)| a == b).count(),
            original_bytes,
            converted_bytes,
            logit_mae: errors.absolute / VOCAB_SIZE as f64,
            logit_rmse: (errors.squared / VOCAB_SIZE as f64).sqrt(),
            logit_max_abs_error: errors.maximum,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{BabelAddress, quantize, tensor_conversion_statistics};

    #[test]
    fn quantization_rounds_ties_to_even_before_clamping() {
        let mut weights = BabelAddress::zero().decode();
        let embedding_units = [
            0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 127.0, -128.5, 127.5, -129.5,
        ];
        for (weight, units) in weights.0[0].iter_mut().zip(embedding_units) {
            *weight = units / 1024.0;
        }

        let (address, _, saturated) = quantize(&weights);
        assert_eq!(
            &address.as_bytes()[..embedding_units.len()],
            &[0, 2, 2, 0, 254, 254, 127, 128, 127, 128]
        );
        assert_eq!(saturated, 2);
        let tensors = tensor_conversion_statistics(&weights, &address);
        assert_eq!(
            tensors.iter().map(|t| t.saturated).sum::<usize>(),
            saturated
        );
        assert_eq!(tensors[0].saturated, 2);
        assert_eq!(tensors[0].max_abs_error, 1.5 / 1024.0);
        assert!(tensors[1..].iter().all(|t| t.max_abs_error == 0.0));
        assert_eq!(
            tensors.last().unwrap().offset + tensors.last().unwrap().elements,
            address.as_bytes().len()
        );
    }
}
