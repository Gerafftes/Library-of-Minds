//! FP32 evolution strategies on an immutable center with a budgeted workspace.

pub mod transformer;

use std::mem::size_of;
use std::ops::Range;
use std::thread;

use serde::{Deserialize, Serialize};

use crate::PARAMETER_COUNT;
use crate::guided::parameter_mask::{Mask, Scope};
use crate::rng::{NumpyRng, SPLITMIX_GAMMA, splitmix_finalize};

pub const NOISE_VERSION: &str = "splitmix64-pcg64-standard-normal-fp32-v1";
const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerScale {
    pub count: usize,
    pub scale: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "version", deny_unknown_fields)]
pub enum Variant {
    #[serde(rename = "es-basic-v1")]
    Basic,
    #[serde(rename = "es-antithetic-v1")]
    Antithetic,
    #[serde(rename = "es-rank-based-v1")]
    RankBased,
    #[serde(rename = "es-layer-scaled-v1")]
    LayerScaled { layers: Box<[LayerScale]> },
    #[serde(rename = "es-masked-v1")]
    Masked {
        dimension: usize,
        editable: Box<[Range<usize>]>,
    },
}

impl Variant {
    pub fn babel_mask(scope: Scope) -> Self {
        Self::Masked {
            dimension: PARAMETER_COUNT,
            editable: Mask::new(scope).mutable_ranges().into(),
        }
    }

    fn span_count(&self, dimension: usize) -> Result<usize> {
        match self {
            Self::LayerScaled { layers } => {
                let mut n = 0usize;
                for layer in layers.iter() {
                    if layer.count == 0 || !layer.scale.is_finite() || layer.scale <= 0.0 {
                        return Err(
                            "Layer spans require a nonempty length and positive finite scale."
                                .into(),
                        );
                    }
                    n = n
                        .checked_add(layer.count)
                        .ok_or("Layer span size overflow.")?;
                }
                if n != dimension {
                    return Err("Layer spans must cover the entire parameter vector.".into());
                }
                Ok(layers.len())
            }
            Self::Masked {
                dimension: expected,
                editable,
            } => {
                if *expected != dimension
                    || editable.is_empty()
                    || editable
                        .iter()
                        .any(|r| r.start >= r.end || r.end > dimension)
                    || editable.windows(2).any(|p| p[0].end > p[1].start)
                {
                    return Err("A mask must match the parameter dimension and contain sorted disjoint spans.".into());
                }
                Ok(editable.len())
            }
            _ => Ok(1),
        }
    }

    fn layout(&self, dimension: usize, count: usize) -> Result<Box<[Span]>> {
        let mut spans = reserved(count)?;
        match self {
            Self::LayerScaled { layers } => {
                let mut start = 0;
                for layer in layers.iter() {
                    let end = start + layer.count;
                    spans.push(Span {
                        range: start..end,
                        scale: layer.scale,
                    });
                    start = end;
                }
            }
            Self::Masked { editable, .. } => {
                spans.extend(
                    editable
                        .iter()
                        .cloned()
                        .map(|range| Span { range, scale: 1.0 }),
                );
            }
            _ => spans.push(Span {
                range: 0..dimension,
                scale: 1.0,
            }),
        }
        Ok(spans.into_boxed_slice())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub variant: Variant,
    pub seed: u64,
    pub population: usize,
    pub sigma: f32,
    pub learning_rate: f32,
    pub workers: usize,
    pub memory_budget_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Perturbation {
    pub seed: u64,
    pub negate: bool,
}

#[derive(Clone, Copy)]
struct Seeds {
    master: u64,
    first: u64,
    paired: bool,
}

impl Seeds {
    fn at(self, candidate: usize) -> Perturbation {
        let slot = if self.paired {
            candidate / 2
        } else {
            candidate
        };
        let nonce = SPLITMIX_GAMMA.wrapping_mul(1 + self.first + slot as u64);
        Perturbation {
            seed: splitmix_finalize(self.master.wrapping_add(nonce)),
            negate: self.paired && candidate % 2 == 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Update {
    Applied,
    SkippedZeroSpread,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Report {
    pub iteration: u64,
    pub evaluations: usize,
    pub reward_mean: f64,
    pub reward_std: f64,
    pub replayed_directions: usize,
    pub realized_update_l2: f64,
    pub update: Update,
}

struct Span {
    range: Range<usize>,
    scale: f32,
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|e| format!("Cannot allocate ES workspace: {e}."))?;
    Ok(buffer)
}

fn buffer<T: Clone>(count: usize, value: T) -> Result<Box<[T]>> {
    let mut values = reserved(count)?;
    values.resize(count, value);
    Ok(values.into_boxed_slice())
}

fn accounted_bytes(config: &Config, dimension: usize, spans: usize) -> Option<usize> {
    let span_config = match &config.variant {
        Variant::LayerScaled { layers } => layers.len().checked_mul(size_of::<LayerScale>())?,
        Variant::Masked { editable, .. } => editable.len().checked_mul(size_of::<Range<usize>>())?,
        _ => 0,
    };
    let rank = if config.variant == Variant::RankBased {
        size_of::<usize>()
    } else {
        0
    };
    let parameters = config
        .workers
        .checked_add(1)?
        .checked_mul(size_of::<f32>())?
        .checked_add(size_of::<f64>())?
        .checked_mul(dimension)?;
    let population = config.population.checked_mul(3 * size_of::<f64>() + rank)?;
    let worker_owned = config.workers.checked_mul(size_of::<Box<[f32]>>())?;
    let threaded = if config.workers > 1 {
        config.workers.checked_mul(
            WORKER_STACK_BYTES + size_of::<thread::ScopedJoinHandle<'static, Result<()>>>(),
        )?
    } else {
        0
    };
    [
        size_of::<Engine>(),
        parameters,
        population,
        worker_owned,
        threaded,
        span_config,
        spans.checked_mul(size_of::<Span>())?,
    ]
    .into_iter()
    .try_fold(0usize, usize::checked_add)
}

pub struct Engine {
    config: Config,
    center: Box<[f32]>,
    completed: u64,
    spans: Box<[Span]>,
    candidates: Box<[Box<[f32]>]>,
    rewards: Box<[f64]>,
    evaluated: Box<[f64]>,
    weights: Box<[f64]>,
    ranks: Box<[usize]>,
    accumulator: Box<[f64]>,
    memory_bytes: usize,
}

impl Engine {
    pub fn new(config: Config, center: Box<[f32]>) -> Result<Self> {
        Self::resume(config, center, 0)
    }

    /// Restore the center and the number of completed iterations from a checkpoint.
    pub fn resume(config: Config, center: Box<[f32]>, completed: u64) -> Result<Self> {
        if center.is_empty() || center.iter().any(|x| !x.is_finite()) {
            return Err("The ES center must be nonempty and finite.".into());
        }
        if config.population < 2
            || !(1..=config.population).contains(&config.workers)
            || (config.variant == Variant::Antithetic && !config.population.is_multiple_of(2))
        {
            return Err("Use at least two candidates, one worker through population size, and even antithetic populations.".into());
        }
        if cfg!(target_arch = "wasm32") && config.workers != 1 {
            return Err("Parallel ES workers require the native engine.".into());
        }
        if [config.sigma, config.learning_rate]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err("ES noise and learning rate must be positive and finite.".into());
        }
        let dimension = center.len();
        let spans = config.variant.span_count(dimension)?;
        let memory_bytes =
            accounted_bytes(&config, dimension, spans).ok_or("ES workspace size overflow.")?;
        if memory_bytes > config.memory_budget_bytes {
            return Err(format!(
                "ES requires {memory_bytes} bytes, above the {}-byte workspace budget.",
                config.memory_budget_bytes
            ));
        }
        let mut candidates = reserved(config.workers)?;
        for _ in 0..config.workers {
            candidates.push(buffer(dimension, 0.0)?);
        }
        let n = config.population;
        Ok(Self {
            spans: config.variant.layout(dimension, spans)?,
            ranks: buffer(
                if config.variant == Variant::RankBased {
                    n
                } else {
                    0
                },
                0,
            )?,
            config,
            center,
            completed,
            candidates: candidates.into_boxed_slice(),
            rewards: buffer(n, 0.0)?,
            evaluated: buffer(n, 0.0)?,
            weights: buffer(n, 0.0)?,
            accumulator: buffer(dimension, 0.0)?,
            memory_bytes,
        })
    }

    pub fn center(&self) -> &[f32] {
        &self.center
    }

    pub fn completed(&self) -> u64 {
        self.completed
    }

    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Rewards from the last successful step, in candidate order.
    pub fn rewards(&self) -> &[f64] {
        &self.rewards
    }

    fn seeds(&self) -> Result<Seeds> {
        let paired = self.config.variant == Variant::Antithetic;
        let count = (self.config.population / if paired { 2 } else { 1 }) as u64;
        let first = self
            .completed
            .checked_mul(count)
            .ok_or("ES seed counter exhausted.")?;
        first
            .checked_add(count)
            .ok_or("ES seed counter exhausted.")?;
        Ok(Seeds {
            master: self.config.seed,
            first,
            paired,
        })
    }

    /// Seed and sign of a candidate in the next iteration.
    pub fn perturbation(&self, candidate: usize) -> Result<Perturbation> {
        if candidate >= self.config.population {
            return Err("ES candidate index is out of bounds.".into());
        }
        Ok(self.seeds()?.at(candidate))
    }

    /// Evaluate one complete population. The objective must be deterministic and read-only.
    pub fn step(&mut self, evaluate: impl Fn(&[f32]) -> f64 + Sync) -> Result<Report> {
        self.step_with_projection(evaluate, |_, _| Ok(()))
    }

    /// Apply a projection to the proposed update before committing it to the center.
    /// Equal rewards skip both the update and the projection.
    pub fn step_with_projection(
        &mut self,
        evaluate: impl Fn(&[f32]) -> f64 + Sync,
        project: impl FnOnce(&[f32], &mut [f32]) -> Result<()>,
    ) -> Result<Report> {
        let seeds = self.seeds()?;
        let candidates = Candidates {
            center: &self.center,
            spans: &self.spans,
            sigma: self.config.sigma,
            seeds,
        };
        candidates.evaluate(&mut self.candidates, &mut self.evaluated, &evaluate)?;
        let (mean, std, spread) = normalize(&self.evaluated, &mut self.weights);
        let mut report = Report {
            iteration: self.completed,
            evaluations: self.config.population,
            reward_mean: mean,
            reward_std: std,
            replayed_directions: 0,
            realized_update_l2: 0.0,
            update: Update::SkippedZeroSpread,
        };
        if spread {
            if self.config.variant == Variant::RankBased {
                centered_ranks(&self.evaluated, &mut self.ranks, &mut self.weights);
            }
            self.update(seeds, &mut report, project)?;
            report.update = Update::Applied;
        }
        std::mem::swap(&mut self.rewards, &mut self.evaluated);
        self.completed += 1;
        Ok(report)
    }

    fn update(
        &mut self,
        seeds: Seeds,
        report: &mut Report,
        project: impl FnOnce(&[f32], &mut [f32]) -> Result<()>,
    ) -> Result<()> {
        self.accumulator.fill(0.0);
        for (index, &weight) in self.weights.iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let mut noise = direction(seeds.at(index));
            for span in &self.spans {
                for sum in &mut self.accumulator[span.range.clone()] {
                    *sum += weight * f64::from(noise(span.scale));
                }
            }
            report.replayed_directions += 1;
        }

        let next = &mut self.candidates[0];
        next.copy_from_slice(&self.center);
        let scale = f64::from(self.config.learning_rate) / self.config.population as f64;
        for span in &self.spans {
            for i in span.range.clone() {
                let before = f64::from(self.center[i]);
                let after = (before + scale * self.accumulator[i]) as f32;
                if !after.is_finite() {
                    return Err(format!("Non-finite ES update at coordinate {i}."));
                }
                next[i] = after;
            }
        }
        project(&self.center, next)?;
        let unchanged = |range: Range<usize>| {
            self.center[range.clone()]
                .iter()
                .zip(&next[range])
                .all(|(&before, &after)| before.to_bits() == after.to_bits())
        };
        let mut change_squared = 0.0;
        let mut offset = 0;
        for span in &self.spans {
            if !unchanged(offset..span.range.start) {
                return Err("ES projection modified a frozen coordinate.".into());
            }
            for i in span.range.clone() {
                if !next[i].is_finite() {
                    return Err(format!("Non-finite ES projection at coordinate {i}."));
                }
                change_squared += (f64::from(next[i]) - f64::from(self.center[i])).powi(2);
            }
            offset = span.range.end;
        }
        if !unchanged(offset..next.len()) {
            return Err("ES projection modified a frozen coordinate.".into());
        }
        std::mem::swap(&mut self.center, next);
        report.realized_update_l2 = libm::sqrt(change_squared);
        Ok(())
    }
}

fn direction(draw: Perturbation) -> impl FnMut(f32) -> f32 {
    let mut rng = NumpyRng::new(draw.seed);
    move |scale| {
        let sample = rng.normal(1.0) * scale;
        if draw.negate { -sample } else { sample }
    }
}

struct Candidates<'a> {
    center: &'a [f32],
    spans: &'a [Span],
    sigma: f32,
    seeds: Seeds,
}

impl Candidates<'_> {
    fn batch(
        &self,
        first: usize,
        buffer: &mut [f32],
        rewards: &mut [f64],
        evaluate: &impl Fn(&[f32]) -> f64,
    ) -> Result<()> {
        for (offset, reward) in rewards.iter_mut().enumerate() {
            let index = first + offset;
            buffer.copy_from_slice(self.center);
            let mut noise = direction(self.seeds.at(index));
            for span in self.spans {
                for i in span.range.clone() {
                    let value = self.center[i] + self.sigma * noise(span.scale);
                    if !value.is_finite() {
                        return Err(format!(
                            "Non-finite ES candidate {index} at coordinate {i}."
                        ));
                    }
                    buffer[i] = value;
                }
            }
            *reward = evaluate(buffer);
            if !reward.is_finite() {
                return Err(format!("Non-finite reward for ES candidate {index}."));
            }
        }
        Ok(())
    }

    fn evaluate(
        &self,
        buffers: &mut [Box<[f32]>],
        rewards: &mut [f64],
        evaluate: &(impl Fn(&[f32]) -> f64 + Sync),
    ) -> Result<()> {
        if buffers.len() == 1 {
            return self.batch(0, &mut buffers[0], rewards, evaluate);
        }
        let workers = buffers.len();
        thread::scope(|scope| {
            let mut handles = reserved(workers)?;
            let mut first = 0;
            let mut rest = rewards;
            let mut outcome = Ok(());
            for (i, buffer) in buffers.iter_mut().enumerate() {
                let count = rest.len().div_ceil(workers - i);
                let (batch, remaining) = rest.split_at_mut(count);
                rest = remaining;
                match thread::Builder::new()
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn_scoped(scope, move || self.batch(first, buffer, batch, evaluate))
                {
                    Ok(handle) => handles.push(handle),
                    Err(error) => {
                        outcome = Err(format!("Cannot start ES worker: {error}."));
                        break;
                    }
                }
                first += count;
            }
            for handle in handles {
                let joined = handle
                    .join()
                    .unwrap_or_else(|_| Err("ES evaluator panicked in a worker.".into()));
                outcome = outcome.and(joined);
            }
            outcome
        })
    }
}

fn normalize(rewards: &[f64], weights: &mut [f64]) -> (f64, f64, bool) {
    if rewards.iter().all(|&r| r == rewards[0]) {
        return (rewards[0], 0.0, false);
    }
    // Scale before squaring so both large and tiny finite rewards remain meaningful.
    let scale = rewards.iter().map(|r| r.abs()).fold(0.0, f64::max);
    let n = rewards.len() as f64;
    for (weight, &reward) in weights.iter_mut().zip(rewards) {
        *weight = reward / scale;
    }
    let mean = (weights.iter().sum::<f64>() / n).clamp(-1.0, 1.0);
    let std = libm::sqrt(weights.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n);
    let reported_std = std.min(1.0) * scale;
    if reported_std == 0.0 {
        return (mean * scale, 0.0, false);
    }
    for weight in weights {
        *weight = (*weight - mean) / std;
    }
    (mean * scale, reported_std, true)
}

fn centered_ranks(rewards: &[f64], ranks: &mut [usize], weights: &mut [f64]) {
    for (i, rank) in ranks.iter_mut().enumerate() {
        *rank = i;
    }
    ranks.sort_unstable_by(|&a, &b| rewards[a].total_cmp(&rewards[b]).then(a.cmp(&b)));
    let mut first = 0;
    while first < ranks.len() {
        let score = rewards[ranks[first]];
        let ties = 1 + ranks[first + 1..].partition_point(|&i| rewards[i] == score);
        let average = first as f64 + (ties - 1) as f64 / 2.0;
        let weight = average / (ranks.len() - 1) as f64 - 0.5;
        for &i in &ranks[first..first + ties] {
            weights[i] = weight;
        }
        first += ties;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(variant: Variant) -> Config {
        Config {
            variant,
            seed: 226,
            population: 16,
            sigma: 0.125,
            learning_rate: 0.25,
            workers: 1,
            memory_budget_bytes: 2 * 1024 * 1024,
        }
    }

    fn bits(center: &[f32]) -> Vec<u32> {
        center.iter().map(|x| x.to_bits()).collect()
    }

    fn objective(center: &[f32]) -> f64 {
        -center
            .iter()
            .map(|x| (f64::from(*x) - 0.5).powi(2))
            .sum::<f64>()
    }

    #[test]
    fn zero_spread_and_rejected_batches_preserve_center_bits() {
        let mut engine = Engine::new(config(Variant::Basic), Box::new([-0.0, 0.5])).unwrap();
        let initial = bits(engine.center());
        let report = engine.step(|_| 7.0).unwrap();
        assert_eq!(report.update, Update::SkippedZeroSpread);
        assert_eq!((report.reward_std, report.replayed_directions), (0.0, 0));
        assert_eq!(bits(engine.center()), initial);
        assert_eq!(engine.completed(), 1);
        assert!(engine.step(|_| f64::NAN).is_err());
        assert_eq!(bits(engine.center()), initial);
        assert_eq!(engine.completed(), 1);
        assert_eq!(engine.rewards(), &[7.0; 16]);

        let mut cfg = config(Variant::LayerScaled {
            layers: Box::new([LayerScale {
                count: 1,
                scale: 4.0,
            }]),
        });
        cfg.learning_rate = f32::MAX;
        let mut engine = Engine::new(cfg, Box::new([-0.0])).unwrap();
        let error = engine.step(|w| f64::from(w[0])).unwrap_err();
        assert!(error.contains("Non-finite ES update"));
        assert_eq!(bits(engine.center()), bits(&[-0.0]));
        assert_eq!(engine.completed(), 0);
        assert_eq!(engine.rewards(), &[0.0; 16]);
    }

    #[test]
    fn projected_center_is_committed_atomically_and_respects_the_mask() {
        let variant = Variant::Masked {
            dimension: 2,
            editable: std::iter::once(1..2).collect(),
        };
        let mut engine = Engine::new(config(variant), Box::new([-0.0, 0.5])).unwrap();
        let rejected = engine.step_with_projection(
            |w| f64::from(w[1]),
            |_, next| {
                next[0] = 0.0;
                Ok(())
            },
        );
        assert!(rejected.unwrap_err().contains("frozen coordinate"));
        assert_eq!(bits(engine.center()), bits(&[-0.0, 0.5]));
        assert_eq!(engine.completed(), 0);
        assert_eq!(engine.rewards(), &[0.0; 16]);

        let skipped = engine
            .step_with_projection(|_| 7.0, |_, _| panic!("zero spread skips projection"))
            .unwrap();
        assert_eq!(skipped.update, Update::SkippedZeroSpread);
        let accepted = engine
            .step_with_projection(
                |w| f64::from(w[1]),
                |before, next| {
                    next[1] = before[1] + 0.25;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(accepted.realized_update_l2, 0.25);
        assert_eq!(bits(engine.center()), bits(&[-0.0, 0.75]));
    }

    #[test]
    fn rank_ties_and_antithetic_seeds_have_exact_semantics() {
        let mut ranks = [0; 4];
        let mut weights = [0.0; 4];
        centered_ranks(&[1.0, 1.0, 3.0, -1.0], &mut ranks, &mut weights);
        assert_eq!(weights, [0.0, 0.0, 0.5, -0.5]);
        let engine = Engine::new(config(Variant::Antithetic), Box::new([0.0])).unwrap();
        for pair in 0..8 {
            let plus = engine.perturbation(2 * pair).unwrap();
            let minus = engine.perturbation(2 * pair + 1).unwrap();
            assert_eq!(plus.seed, minus.seed);
            assert!(!plus.negate && minus.negate);
        }
        assert!(engine.perturbation(16).is_err());
    }

    #[test]
    fn restart_recreates_the_uninterrupted_stream() {
        let cfg = config(Variant::Antithetic);
        let mut running = Engine::new(cfg.clone(), Box::new([-1.0, 3.0, 0.25])).unwrap();
        running.step(objective).unwrap();
        running.step(|_| 7.0).unwrap();
        let mut restored =
            Engine::resume(cfg, running.center().into(), running.completed()).unwrap();
        for _ in 0..5 {
            assert_eq!(restored.perturbation(15), running.perturbation(15));
            assert_eq!(restored.step(objective), running.step(objective));
            assert_eq!(bits(restored.center()), bits(running.center()));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn serial_and_parallel_have_identical_reduction_for_uneven_batches() {
        let mut cfg = config(Variant::RankBased);
        cfg.population = 19;
        cfg.memory_budget_bytes = 12 * 1024 * 1024;
        let initial = Box::new([-1.25, 0.75, -0.0, 0.99]);
        let mut serial = Engine::new(cfg.clone(), initial.clone()).unwrap();
        cfg.workers = 4;
        let mut parallel = Engine::new(cfg, initial).unwrap();
        for _ in 0..8 {
            assert_eq!(serial.step(objective), parallel.step(objective));
            assert_eq!(bits(serial.center()), bits(parallel.center()));
            assert_eq!(serial.rewards(), parallel.rewards());
        }
    }

    #[test]
    fn budget_and_layout_errors_reject_before_the_first_evaluation() {
        let mut cfg = config(Variant::Basic);
        let initial = Box::new([0.0; 32]);
        let memory = Engine::new(cfg.clone(), initial.clone())
            .unwrap()
            .memory_bytes();
        cfg.memory_budget_bytes = memory - 1;
        assert!(Engine::new(cfg.clone(), initial.clone()).is_err());
        cfg.memory_budget_bytes = memory;
        assert!(Engine::new(cfg.clone(), initial.clone()).is_ok());
        cfg.variant = Variant::Masked {
            dimension: 32,
            editable: Box::new([0..8, 7..32]),
        };
        assert!(Engine::new(cfg, initial).is_err());
        let mut engine = Engine::resume(config(Variant::Basic), Box::new([0.0]), u64::MAX).unwrap();
        assert!(
            engine
                .step(|_| panic!("seed overflow should be rejected"))
                .is_err()
        );
    }
}
