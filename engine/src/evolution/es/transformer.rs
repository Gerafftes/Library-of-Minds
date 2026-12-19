//! Canonical Q8 projection and reusable transformer scoring for ES.

use std::ops::Range;

use serde::Serialize;

use crate::babel::{BabelAddress, scale};
use crate::benchmark::retrieval::{Bank, fitness};
use crate::inference::{DecodeContext, project_readout};
use crate::research_weights::tensor_catalog;
use crate::weights::{SPECS, Weights};
use crate::{EMBEDDING_DIM, PARAMETER_COUNT};

pub const TENSORS: usize = SPECS.len();

pub fn decoded_center(address: &BabelAddress) -> Box<[f32]> {
    address.decode().0.into_iter().flatten().collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct TensorQuantization {
    pub coordinates: u64,
    pub fp_changed: u64,
    pub q8_changed: u64,
    pub rounded_away: u64,
    pub clipped_away: u64,
    pub clipped: u64,
    pub quantization_square: f64,
    pub fp_change_square: f64,
    pub q8_change_square: f64,
    pub fp_noise_square_in_q8_units: f64,
}

impl TensorQuantization {
    pub fn add(&mut self, rhs: Self) {
        self.coordinates += rhs.coordinates;
        self.fp_changed += rhs.fp_changed;
        self.q8_changed += rhs.q8_changed;
        self.rounded_away += rhs.rounded_away;
        self.clipped_away += rhs.clipped_away;
        self.clipped += rhs.clipped;
        self.quantization_square += rhs.quantization_square;
        self.fp_change_square += rhs.fp_change_square;
        self.q8_change_square += rhs.q8_change_square;
        self.fp_noise_square_in_q8_units += rhs.fp_noise_square_in_q8_units;
    }
}

#[derive(Serialize)]
pub struct TensorStep {
    pub name: &'static str,
    pub q8_step: f32,
    pub editable_coordinates: usize,
}

struct Span {
    range: Range<usize>,
    tensor: usize,
    scale: f32,
}

/// Reuse the canonical buffers while shadow-projecting the editable coordinates.
pub struct Projector {
    spans: Vec<Span>,
    editable: Box<[Range<usize>]>,
    address: BabelAddress,
    decoded: Box<[f32]>,
}

impl Projector {
    pub fn new(anchor: &BabelAddress, editable: &[Range<usize>]) -> Result<Self, String> {
        if editable.is_empty()
            || editable
                .iter()
                .any(|r| r.start >= r.end || r.end > PARAMETER_COUNT)
            || editable.windows(2).any(|p| p[0].end > p[1].start)
        {
            return Err("Select nonempty, ordered, disjoint Babel coordinate spans.".into());
        }
        let mut spans = Vec::new();
        for (tensor, info) in tensor_catalog().iter().enumerate() {
            for region in editable {
                let start = region.start.max(info.start);
                let end = region.end.min(info.start + info.count);
                if start < end {
                    spans.push(Span {
                        range: start..end,
                        tensor,
                        scale: scale(tensor, SPECS[tensor]),
                    });
                }
            }
        }
        Ok(Self {
            spans,
            editable: editable.into(),
            address: anchor.clone(),
            decoded: decoded_center(anchor),
        })
    }

    pub fn tensor_steps(&self) -> Vec<TensorStep> {
        tensor_catalog()
            .iter()
            .enumerate()
            .map(|(i, info)| TensorStep {
                name: info.name,
                q8_step: scale(i, SPECS[i]),
                editable_coordinates: self
                    .spans
                    .iter()
                    .filter(|s| s.tensor == i)
                    .map(|s| s.range.len())
                    .sum(),
            })
            .collect()
    }

    pub fn detect_frozen_change(&self, candidate: &[f32]) -> bool {
        if candidate.len() != PARAMETER_COUNT {
            return true;
        }
        let mut offset = 0;
        for span in &self.editable {
            if candidate[offset..span.start] != self.decoded[offset..span.start] {
                return true;
            }
            offset = span.end;
        }
        candidate[offset..] != self.decoded[offset..]
    }

    pub fn project(
        &mut self,
        candidate: &[f32],
        center: &[f32],
        center_address: &BabelAddress,
    ) -> Result<[TensorQuantization; TENSORS], String> {
        if center.len() != PARAMETER_COUNT || self.detect_frozen_change(candidate) {
            return Err(
                "FP32 proposal must match the canonical dimension and frozen coordinates.".into(),
            );
        }
        let mut audit = [TensorQuantization::default(); TENSORS];
        let before = center_address.as_bytes();
        let bytes = self.address.as_mut_bytes();
        for span in &self.spans {
            let a = &mut audit[span.tensor];
            a.coordinates += span.range.len() as u64;
            let q8_step = f64::from(span.scale);
            for i in span.range.clone() {
                let value = candidate[i];
                if !value.is_finite() {
                    return Err(format!("Nonfinite FP32 proposal at coordinate {i}."));
                }
                let (code, clipped) = crate::babel::quantize_value(value, span.scale);
                let decoded = f32::from(code) * span.scale;
                let fp_delta = f64::from(value) - f64::from(center[i]);
                let q_delta = f64::from(i16::from(code) - i16::from(before[i] as i8)) * q8_step;
                let changed = fp_delta != 0.0;
                let q_changed = q_delta != 0.0;
                a.fp_changed += u64::from(changed);
                a.q8_changed += u64::from(q_changed);
                a.clipped += u64::from(clipped);
                a.clipped_away += u64::from(changed && !q_changed && clipped);
                a.rounded_away += u64::from(changed && !q_changed && !clipped);
                a.quantization_square += (f64::from(decoded) - f64::from(value)).powi(2);
                a.fp_change_square += fp_delta.powi(2);
                a.q8_change_square += q_delta.powi(2);
                a.fp_noise_square_in_q8_units += (fp_delta / q8_step).powi(2);
                bytes[i] = code as u8;
                self.decoded[i] = decoded;
            }
        }
        Ok(audit)
    }

    pub fn address(&self) -> &BabelAddress {
        &self.address
    }

    pub fn decoded(&self) -> &[f32] {
        &self.decoded
    }
}

/// Score flat FP32 parameters, with the original trunk's exact cached readout inputs when frozen.
struct FrozenReadouts {
    trunk: Box<[f32]>,
    inputs: Vec<[f32; EMBEDDING_DIM]>,
}

pub struct Evaluator<'a> {
    bank: &'a Bank,
    trunk: Option<FrozenReadouts>,
    weights: Weights,
    context: DecodeContext,
}

impl<'a> Evaluator<'a> {
    pub fn new(bank: &'a Bank, anchor: &BabelAddress, frozen_trunk: bool) -> Self {
        let weights = anchor.decode();
        let mut context = DecodeContext::new();
        let trunk = frozen_trunk.then(|| {
            let n = TENSORS - 2;
            let frozen: Box<_> = weights.0[..n].iter().flatten().copied().collect();
            let inputs = bank
                .rows()
                .map(|row| {
                    context.start(&row.prompt);
                    context.readout_input(&weights)
                })
                .collect();
            FrozenReadouts {
                trunk: frozen,
                inputs,
            }
        });
        Self {
            bank,
            trunk,
            weights,
            context,
        }
    }

    pub fn score(&mut self, candidate: &[f32]) -> Result<fitness::FitnessScores, String> {
        if candidate.len() != PARAMETER_COUNT {
            return Err("Invalid FP32 transformer vector dimension.".into());
        }
        if let Some(readout) = &self.trunk {
            let offset = readout.trunk.len();
            if candidate[..offset] != *readout.trunk {
                return Err("FP32 proposal differs from the cached trunk.".into());
            }
            let [weights, bias] = &mut self.weights.0[TENSORS - 2..] else {
                unreachable!()
            };
            let (w, b) = candidate[offset..].split_at(weights.len());
            weights.copy_from_slice(w);
            bias.copy_from_slice(b);
            let mut rows = readout.inputs.iter();
            Ok(fitness::score_logits(self.bank, |_| {
                project_readout(&self.weights, rows.next().expect("one input per bank row"))
            })
            .0)
        } else {
            let mut tail = candidate;
            for weights in &mut self.weights.0 {
                let (tensor, rest) = tail.split_at(weights.len());
                weights.copy_from_slice(tensor);
                tail = rest;
            }
            Ok(fitness::score_logits(self.bank, |row| {
                self.context.start(&row.prompt);
                self.context.logits(&self.weights)
            })
            .0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babel::encode_weights;
    use crate::guided::frozen_core::Benchmark;

    #[test]
    fn flat_projection_matches_the_canonical_codec_on_off_grid_values() {
        let address = BabelAddress::seeded(226, 0);
        let before = decoded_center(&address);
        let mut after = before.clone();
        for (i, value) in after.iter_mut().enumerate() {
            *value += (i % 23) as f32 * 0.000931 - 0.0084;
        }
        let mut projector =
            Projector::new(&address, std::slice::from_ref(&(0..PARAMETER_COUNT))).unwrap();
        projector.project(&after, &before, &address).unwrap();
        let mut native = address.decode();
        let mut tail = &after[..];
        for tensor in &mut native.0 {
            let (current, rest) = tail.split_at(tensor.len());
            tensor.copy_from_slice(current);
            tail = rest;
        }
        assert_eq!(*projector.address(), encode_weights(&native));
        assert_eq!(
            projector.decoded(),
            decoded_center(projector.address()).as_ref()
        );
    }

    #[test]
    fn candidate_audit_distinguishes_rounded_away_and_clipped_away() {
        let catalog = tensor_catalog();
        let tensor = catalog
            .iter()
            .position(|info| info.name == "byte_head.weight")
            .unwrap();
        let start = catalog[tensor].start;
        let step = scale(tensor, SPECS[tensor]);
        let mut address = BabelAddress::zero();
        address.as_mut_bytes()[start] = 127;
        let center = decoded_center(&address);
        let mut proposal = center.clone();
        proposal[start] += 2.0 * step;
        proposal[start + 1] += 0.25 * step;
        proposal[start + 2] += 0.75 * step;
        let mut projector =
            Projector::new(&address, std::slice::from_ref(&(start..start + 3))).unwrap();
        let reports = projector.project(&proposal, &center, &address).unwrap();
        let report = &reports[tensor];
        assert_eq!(report.coordinates, 3);
        assert_eq!((report.fp_changed, report.q8_changed), (3, 1));
        assert_eq!(
            (report.rounded_away, report.clipped_away, report.clipped),
            (1, 1, 1)
        );
        assert_eq!(
            &projector.address().as_bytes()[start..start + 3],
            &[127, 0, 1]
        );
    }

    #[test]
    fn cached_and_full_forward_agree_for_nonquantized_heads() {
        let address = BabelAddress::seeded(226, 0);
        let bank = Bank::discovery(Benchmark::Character, 74101);
        let mut cached = Evaluator::new(&bank, &address, true);
        let mut full = Evaluator::new(&bank, &address, false);
        let mut values = decoded_center(&address);
        values[PARAMETER_COUNT - 57] += 0.001072;
        assert_eq!(
            serde_json::to_value(cached.score(&values).unwrap()).unwrap(),
            serde_json::to_value(full.score(&values).unwrap()).unwrap(),
        );
        values[0] += 1.0;
        assert!(cached.score(&values).is_err());
    }
}
