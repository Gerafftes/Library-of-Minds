use serde::Serialize;

use crate::research_weights::{MutationConfig, MutationMethod};
use crate::rng::splitmix_finalize;

pub const VERSION: &str = "adaptive-signed-q8-v2";

#[derive(Clone, Copy, Default, Debug, Serialize)]
pub struct OperatorCounts {
    pub attempts: u32,
    pub improvements: u32,
}

#[derive(Default)]
pub(crate) struct Adaptive {
    pub counts: [OperatorCounts; 3],
    scale: i32,
    consecutive: i32,
}

impl Adaptive {
    pub fn proposal(&self, seed: u32, base: &MutationConfig) -> (usize, MutationConfig) {
        let specialized = matches!(
            base.method,
            MutationMethod::Bias | MutationMethod::LayerNorm | MutationMethod::Sparsity
        );
        let weights = self
            .counts
            .map(|i| 1 + (4 * i.improvements) / (1 + i.attempts));
        let operator = if specialized {
            1
        } else {
            let mut draw = splitmix_finalize(u64::from(seed) ^ 0xdec4_913b)
                % u64::from(weights.iter().sum::<u32>());
            weights
                .iter()
                .position(|&weight| {
                    if draw < u64::from(weight) {
                        true
                    } else {
                        draw -= u64::from(weight);
                        false
                    }
                })
                .unwrap()
        };
        let scale = 2_f64.powi(self.scale);
        let mut config = base.clone();
        config.method = [
            MutationMethod::Single,
            match base.method {
                MutationMethod::Single | MutationMethod::Block => MutationMethod::Multiple,
                method => method,
            },
            MutationMethod::Block,
        ][operator];
        config.rate = (base.rate * scale).clamp(0.00001, 0.05);
        config.strength = (f64::from(base.strength) * scale).round().clamp(1.0, 32.0) as u8;
        config.max_changes = config.max_changes.min(5414);
        (operator, config)
    }

    pub fn observe(&mut self, operator: usize, improved: bool) {
        let count = &mut self.counts[operator];
        count.attempts += 1;
        count.improvements += u32::from(improved);
        self.consecutive = if improved {
            self.consecutive.max(0) + 1
        } else {
            self.consecutive.min(0) - 1
        };
        if self.consecutive.abs() == 4 {
            self.scale = (self.scale + self.consecutive.signum()).clamp(-8, 5);
            self.consecutive = 0;
        }
    }
}
