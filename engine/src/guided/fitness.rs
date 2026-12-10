use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::benchmark::{Family, Profile, v2};

use super::frozen_core::Metrics;

pub const VERSION: &str = "guided-discovery-fitness-v1";
pub const FROZEN_CORE_VERSION: &str = "frozen-core-fitness-v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrozenCoreFitness {
    #[default]
    Likelihood,
    AnswerMass,
    ConditionalTarget,
    PairExact,
    Sensitivity,
    Combined,
}

impl FrozenCoreFitness {
    pub(crate) fn score(self, target_log_probability: f64, metrics: &Metrics) -> f64 {
        match self {
            Self::Likelihood => target_log_probability,
            Self::AnswerMass => metrics.mean_log_answer_mass,
            Self::ConditionalTarget => metrics.conditional_target_probability,
            Self::PairExact => metrics.pair_exact.expect("pair fitness needs retrieval"),
            Self::Sensitivity => metrics.correct_sensitivity,
            Self::Combined => {
                0.35 * metrics.mean_log_answer_mass
                    + 0.65 * metrics.mean_log_conditional_target
                    + 0.20 * metrics.correct_sensitivity
                    + 0.20 * metrics.pair_exact.unwrap_or(0.0)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fitness {
    #[default]
    Likelihood,
    Exact,
    ByteMatch,
    Balanced,
    Staged,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceOrigin {
    pub model_id: String,
    pub fp32_weight_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuidedConfig {
    pub families: Vec<Family>,
    pub fitness: Fitness,
    pub constant_penalty: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceOrigin>,
}

impl GuidedConfig {
    pub(crate) fn validate(&self) -> Result<(), String> {
        let unique: BTreeSet<_> = self.families.iter().collect();
        if unique.is_empty()
            || unique.len() != self.families.len()
            || !unique.iter().all(|family| v2::FAMILIES.contains(family))
            || !(0.0..=1.0).contains(&self.constant_penalty)
        {
            return Err(
                "Choose distinct V2 families and a constant penalty between zero and one.".into(),
            );
        }
        if self.reference.as_ref().is_some_and(|origin| {
            [&origin.model_id, &origin.fp32_weight_hash]
                .iter()
                .any(|id| {
                    id.len() != 64
                        || !id
                            .bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                })
        }) {
            return Err("Malformed reference provenance identity.".into());
        }
        Ok(())
    }
}

pub(crate) fn score(profile: &Profile, config: &GuidedConfig) -> f64 {
    let mut families = BTreeMap::<Family, BTreeMap<&str, (u32, u32)>>::new();
    let mut first_bytes = BTreeMap::<Family, BTreeMap<u8, u32>>::new();
    let mut first_targets = BTreeMap::<Family, BTreeMap<u8, u32>>::new();
    for row in &profile.examples {
        let (hits, total) = families
            .entry(row.task.family)
            .or_default()
            .entry(&row.task.target)
            .or_default();
        *hits += u32::from(row.exact_match);
        *total += 1;
        *first_bytes
            .entry(row.task.family)
            .or_default()
            .entry(row.generated[0])
            .or_default() += 1;
        *first_targets
            .entry(row.task.family)
            .or_default()
            .entry(row.task.target.as_bytes()[0])
            .or_default() += 1;
    }
    let count = config.families.len() as f64;
    let balanced = families
        .values()
        .map(|classes| {
            classes
                .values()
                .map(|&(h, n)| f64::from(h) / f64::from(n))
                .sum::<f64>()
                / classes.len() as f64
        })
        .sum::<f64>()
        / count;
    let excess = profile
        .per_family
        .iter()
        .map(|r| {
            let max = |frequencies: &BTreeMap<u8, u32>| *frequencies.values().max().unwrap();
            f64::from(max(&first_bytes[&r.family]).saturating_sub(max(&first_targets[&r.family])))
                / f64::from(r.task_count)
        })
        .sum::<f64>()
        / count;
    let mean_exact = profile.per_family.iter().map(|r| r.exact_rate).sum::<f64>() / count;
    let likelihood = profile.mean_log_probability;
    let value = match config.fitness {
        Fitness::Likelihood => likelihood,
        Fitness::Exact => mean_exact,
        Fitness::ByteMatch => profile.byte_match_rate,
        Fitness::Balanced => balanced,
        Fitness::Staged => {
            // Fixed milestones put all candidates on the same scale throughout the run.
            if excess > 0.0 {
                libm::exp(likelihood) - excess
            } else {
                1.0 + balanced + 0.25 * profile.byte_match_rate + 0.01 * libm::exp(likelihood)
            }
        }
    };
    value - config.constant_penalty * excess
}
