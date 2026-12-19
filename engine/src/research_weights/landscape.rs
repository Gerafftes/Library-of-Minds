//! Parent-relative distances and norm-matched sparse Q8 perturbations.

use serde::Serialize;

use super::{Change, ProjectionAudit, tensor_catalog};
use crate::babel::{ADDRESS_BYTES, BabelAddress, scale};
use crate::weights::SPECS;

#[derive(Debug, Serialize)]
pub struct ParameterDistance {
    pub hamming: usize,
    pub absolute_q8: u64,
    pub decoded_l2: f64,
    pub tensor_normalized_rms: f64,
}

pub struct Geometry<'a> {
    parent: &'a BabelAddress,
    code_rms_floor: [f64; SPECS.len()],
}

pub struct NormalizedEdit {
    pub address: BabelAddress,
    pub gain: f64,
    pub max_norm: f64,
    pub audit: ProjectionAudit,
}

impl<'a> Geometry<'a> {
    pub fn new(parent: &'a BabelAddress) -> Self {
        let code_rms_floor = std::array::from_fn(|tensor| {
            let info = &tensor_catalog()[tensor];
            let sum_squares: f64 = parent.as_bytes()[info.range()]
                .iter()
                .map(|&code| f64::from(code as i8).powi(2))
                .sum();
            (sum_squares / info.count as f64).sqrt().max(1.0)
        });
        Self {
            parent,
            code_rms_floor,
        }
    }

    pub fn distances(&self, child: &BabelAddress) -> ParameterDistance {
        let mut hamming = 0;
        let mut absolute_q8 = 0;
        let mut decoded_squared = 0.0;
        let mut normalized_squared = 0.0;
        for (index, tensor) in tensor_catalog().iter().enumerate() {
            let mut squared_codes = 0;
            for (&before, &after) in self.parent.as_bytes()[tensor.range()]
                .iter()
                .zip(&child.as_bytes()[tensor.range()])
            {
                let delta = u64::from((before as i8).abs_diff(after as i8));
                hamming += usize::from(delta != 0);
                absolute_q8 += delta;
                squared_codes += delta * delta;
            }
            // The canonical steps are powers of two, so the decoded difference is exact.
            decoded_squared += squared_codes as f64 * f64::from(scale(index, SPECS[index])).powi(2);
            normalized_squared += squared_codes as f64 / self.code_rms_floor[index].powi(2);
        }
        ParameterDistance {
            hamming,
            absolute_q8,
            decoded_l2: decoded_squared.sqrt(),
            tensor_normalized_rms: (normalized_squared / ADDRESS_BYTES as f64).sqrt(),
        }
    }

    pub fn match_norm(&self, direction: &[Change], target: f64) -> Result<NormalizedEdit, String> {
        if direction.is_empty()
            || !target.is_finite()
            || target <= 0.0
            || direction
                .windows(2)
                .any(|pair| pair[0].index >= pair[1].index)
        {
            return Err("Use a nonempty ordered Q8 direction and a positive finite norm.".into());
        }
        let tensors = tensor_catalog();
        let mut entries = Vec::with_capacity(direction.len());
        for change in direction {
            if self.parent.as_bytes().get(change.index).copied() != Some(change.before as u8)
                || change.before == change.after
            {
                return Err("The sparse direction must be a realized edit of the parent.".into());
            }
            let tensor = tensors.partition_point(|t| t.start <= change.index) - 1;
            entries.push((*change, self.code_rms_floor[tensor].powi(-2)));
        }

        let project = |change: Change, gain: f64| {
            let step = (f64::from(change.after) - f64::from(change.before)) * gain;
            let rounded = step.round_ties_even();
            let intended = f64::from(change.before) + rounded;
            (step, rounded, intended, intended.clamp(-128.0, 127.0))
        };
        let norm = |gain| {
            let square: f64 = entries
                .iter()
                .map(|&(change, inverse_rms_squared)| {
                    let (_, _, _, after) = project(change, gain);
                    (after - f64::from(change.before)).powi(2) * inverse_rms_squared
                })
                .sum();
            (square / ADDRESS_BYTES as f64).sqrt()
        };
        let mut low = 0.0;
        let mut high = 256.0; // Every nonzero direction component can reach its Q8 boundary.
        let max_norm = norm(high);
        for _ in 0..40 {
            let middle = (low + high) / 2.0;
            if norm(middle) < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        let gain = if (norm(low) - target).abs() <= (norm(high) - target).abs() {
            low
        } else {
            high
        };
        let mut address = self.parent.clone();
        let mut audit = ProjectionAudit::default();
        for &change in direction {
            let (step, rounded, intended, after) = project(change, gain);
            address.as_mut_bytes()[change.index] = after as i8 as u8;
            audit.requested_q8_l1 += step.abs();
            audit.rounded_sites += usize::from(step != rounded);
            audit.rounded_to_zero += usize::from(rounded == 0.0 && step != 0.0);
            audit.clipped_sites += usize::from(intended != after);
        }
        Ok(NormalizedEdit {
            address,
            gain,
            max_norm,
            audit,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::research_weights::{MutationConfig, MutationMethod, mutate, mutate_audited};

    #[test]
    fn signed_and_decoded_distances_use_canonical_scales_and_a_zero_rms_floor() {
        let parent = BabelAddress::zero();
        let mut child = parent.clone();
        let last = ADDRESS_BYTES - 1;
        child.as_mut_bytes()[0] = (-2i8) as u8;
        child.as_mut_bytes()[last] = 3;
        let d = Geometry::new(&parent).distances(&child);
        assert_eq!((d.hamming, d.absolute_q8), (2, 5));
        assert!((d.decoded_l2 - (2.0_f64 / 1024.0).hypot(3.0 / 256.0)).abs() < 1e-14);
        assert_eq!(
            d.tensor_normalized_rms,
            (13.0 / ADDRESS_BYTES as f64).sqrt()
        );
    }

    #[test]
    fn normalization_records_rounding_clipping_and_preserves_sparse_support() {
        let mut parent = BabelAddress::zero();
        parent.as_mut_bytes()[0] = 126;
        let geo = Geometry::new(&parent);
        let direction = [
            Change {
                index: 0,
                before: 126,
                after: 127,
            },
            Change {
                index: 1,
                before: 0,
                after: 1,
            },
        ];
        let edit = geo.match_norm(&direction, 100.0).unwrap();
        let result = geo.distances(&edit.address);
        assert_eq!((result.hamming, result.absolute_q8), (2, 128));
        assert_eq!(result.tensor_normalized_rms, edit.max_norm);
        assert_eq!(edit.audit.clipped_sites, 2);
        assert!(edit.audit.rounded_sites > 0);
        let edit = geo
            .match_norm(&direction, result.tensor_normalized_rms / 2.0)
            .unwrap();
        assert!(geo.distances(&edit.address).tensor_normalized_rms < edit.max_norm);
    }

    #[test]
    fn recording_boundary_events_preserves_existing_mutation_stream() {
        let parent = BabelAddress::from_bytes(&[127; ADDRESS_BYTES]).unwrap();
        let config = MutationConfig {
            method: MutationMethod::Multiple,
            rate: 1.0,
            max_changes: 108,
            strength: 32,
            ..MutationConfig::default()
        };
        let (child, changes, audit) = mutate_audited(&parent, &config, 226).unwrap();
        assert_eq!((child, changes), mutate(&parent, &config, 226).unwrap());
        assert!((1..108).contains(&audit.clipped_sites));
        assert_eq!(audit.reflected_sites, audit.clipped_sites);
        assert_eq!(audit.rounded_sites, 0);
    }
}
