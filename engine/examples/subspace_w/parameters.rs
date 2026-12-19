use super::{Result, VERSION, discovery, read_address, validation};
use mind_engine::PARAMETER_COUNT as P;
use mind_engine::babel::BabelAddress;
use mind_engine::benchmark::retrieval::Bank;
use mind_engine::evolution::es::transformer::{Evaluator, Projector, decoded_center};
use mind_engine::evolution::es::{Config, Engine, NOISE_VERSION, Report, Variant};
use mind_engine::research_weights::{Distribution, generate};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub(super) const SEEDS: [u64; 6] = [226, 7, 73, 733, 7333, 73333];
const DIMS: [usize; 4] = [16, 64, 256, 1024];
const N: usize = 32;
const SCOUT: usize = N + 2;
const ROUNDS: usize = 6;
const SIGMA: f32 = 0.015625;
const ALPHA: f32 = 0.25;
const BUDGET: usize = SCOUT + ROUNDS * (N + 1);
const VALIDATION_SEED: u64 = 74_950;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Full,
    Random,
    Discovery,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Random => "random",
            Self::Discovery => "discovery",
        }
    }
}

#[derive(Clone, Copy)]
struct Job {
    seed: u64,
    kind: Kind,
    dimension: usize,
}

impl Job {
    fn name(self) -> String {
        format!("{}-{}-{}", self.seed, self.kind.name(), self.dimension)
    }
}

fn jobs(seeds: &[u64]) -> Vec<Job> {
    let arms = [(Kind::Full, P)].into_iter().chain(
        [Kind::Random, Kind::Discovery]
            .into_iter()
            .flat_map(|kind| DIMS.map(|d| (kind, d))),
    );
    arms.flat_map(|(kind, dimension)| {
        seeds.iter().map(move |&seed| Job {
            seed,
            kind,
            dimension,
        })
    })
    .collect()
}

struct Basis {
    rows: Vec<(u16, f32)>,
    fallback_columns: usize,
    digest: String,
}

impl Basis {
    fn full() -> Self {
        Self {
            rows: Vec::new(),
            fallback_columns: 0,
            digest: "identity".into(),
        }
    }

    fn partition(seed: u64, dimension: usize, fitted: Option<&[f32]>) -> Self {
        let mut order: Vec<_> = (0..P as u32)
            .map(|index| {
                let mut hash = Sha256::new();
                hash.update(b"phase-7.4-W-basis-v1");
                hash.update(seed.to_le_bytes());
                hash.update(index.to_le_bytes());
                let hash = hash.finalize();
                (
                    u64::from_le_bytes(hash[..8].try_into().unwrap()),
                    index,
                    hash[8] & 1 == 0,
                )
            })
            .collect();
        order.sort_unstable();
        let mut rows = vec![(0u16, 0.0); P];
        let mut signs = vec![0.0; P];
        let mut signs_squared = vec![0.0; dimension];
        for (rank, (_, index, positive)) in order.into_iter().enumerate() {
            let column = rank % dimension;
            let i = index as usize;
            signs[i] = if positive { 1.0 } else { -1.0 };
            signs_squared[column] += 1.0;
            rows[i] = (column as u16, fitted.map_or(signs[i], |weights| weights[i]));
        }
        let mut norms = vec![0.0_f64; dimension];
        for (column, value) in &rows {
            norms[usize::from(*column)] += f64::from(*value).powi(2);
        }
        let fallback_columns = norms.iter().filter(|&&norm| norm == 0.0).count();
        let inverse: Vec<_> = norms
            .iter()
            .zip(signs_squared)
            .map(|(&n, count)| {
                if n == 0.0 {
                    f64::sqrt(count).recip()
                } else {
                    n.sqrt().recip()
                }
            })
            .collect();
        let mut hash = Sha256::new();
        for ((column, value), sign) in rows.iter_mut().zip(signs) {
            let j = usize::from(*column);
            let v = if norms[j] == 0.0 { sign } else { *value };
            *value = (f64::from(v) * inverse[j]) as f32;
            hash.update(column.to_le_bytes());
            hash.update(value.to_le_bytes());
        }
        Self {
            rows,
            fallback_columns,
            digest: format!("{:x}", hash.finalize()),
        }
    }

    fn expand(&self, theta: &[f32], z: &[f32], output: &mut [f32]) {
        if self.rows.is_empty() {
            for ((out, &anchor), &value) in output.iter_mut().zip(theta).zip(z) {
                *out = anchor + value;
            }
        } else {
            for ((out, &anchor), &(column, value)) in output.iter_mut().zip(theta).zip(&self.rows) {
                *out = anchor + value * z[usize::from(column)];
            }
        }
    }
}

fn config(seed: u64, dimension: usize) -> Config {
    let multiplier = (P as f32 / dimension as f32).sqrt();
    Config {
        variant: Variant::Basic,
        seed,
        population: N,
        sigma: SIGMA * multiplier,
        learning_rate: ALPHA * multiplier,
        workers: 1,
        memory_budget_bytes: 2 * 1024 * 1024,
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Trial {
    id: String,
    combined: f64,
    raw_exact: f64,
    changed_q8: u64,
    clipping: u64,
    rms_q8: f64,
}

impl Trial {
    fn better_than(&self, other: &Self) -> bool {
        self.combined
            .total_cmp(&other.combined)
            .then(other.id.cmp(&self.id))
            .is_gt()
    }
}

struct Winner {
    trial: Trial,
    address: BabelAddress,
    coefficients: Box<[f32]>,
}

struct Search<'a> {
    anchor: &'a BabelAddress,
    theta: Box<[f32]>,
    basis: &'a Basis,
    evaluator: Evaluator<'a>,
    projector: Projector,
    flat: Box<[f32]>,
    best: Option<Winner>,
    trace: Vec<Trial>,
}

impl<'a> Search<'a> {
    fn new(bank: &'a Bank, anchor: &'a BabelAddress, basis: &'a Basis) -> Result<Self> {
        Ok(Self {
            anchor,
            theta: decoded_center(anchor),
            basis,
            evaluator: Evaluator::new(bank, anchor, false),
            projector: Projector::new(anchor, std::slice::from_ref(&(0..P)))?,
            flat: vec![0.0; P].into_boxed_slice(),
            best: None,
            trace: Vec::new(),
        })
    }

    fn evaluate(&mut self, z: &[f32]) -> std::result::Result<f64, String> {
        self.basis.expand(&self.theta, z, &mut self.flat);
        let stats = self
            .projector
            .project(&self.flat, &self.theta, self.anchor)?;
        let address = self.projector.address();
        let scores = self.evaluator.score(self.projector.decoded())?;
        let trial = Trial {
            id: address.model_id(),
            combined: scores.combined,
            raw_exact: scores.raw_exact,
            changed_q8: stats.iter().map(|t| t.q8_changed).sum(),
            clipping: stats.iter().map(|t| t.clipped).sum(),
            rms_q8: (stats.iter().map(|t| t.q8_change_square).sum::<f64>() / P as f64).sqrt(),
        };
        if self
            .best
            .as_ref()
            .is_none_or(|b| trial.better_than(&b.trial))
        {
            self.best = Some(Winner {
                trial: trial.clone(),
                address: address.clone(),
                coefficients: z.into(),
            });
        }
        self.trace.push(trial);
        Ok(scores.combined)
    }
}

fn step(engine: &mut Engine, search: &mut Search) -> Result<Report> {
    let guard = Mutex::new(search);
    Ok(engine.step(|z| guard.lock().unwrap().evaluate(z).unwrap_or(f64::NAN))?)
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec(value)?)?;
    Ok(())
}

fn write_vector(path: &Path, values: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(path, bytes)?;
    Ok(())
}

fn read_vector(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.len() != 4 * P {
        return Err("The discovery draft must cover every model coordinate.".into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn scout(work: &Path, seed: u64, bank: &Bank) -> Result<()> {
    let started = Instant::now();
    let address = generate(Distribution::ArchitectureAware, seed);
    let recipe = config(790_000 + seed, P);
    let mut engine = Engine::new(recipe.clone(), vec![0.0; P].into())?;
    let basis = Basis::full();
    let mut search = Search::new(bank, &address, &basis)?;
    search.evaluate(engine.center())?;
    let report = step(&mut engine, &mut search)?;
    search.evaluate(engine.center())?;
    assert_eq!(search.trace.len(), SCOUT);
    assert_eq!(search.trace[0].id, address.model_id());
    write_vector(&work.join(format!("scout-{seed}.f32le")), engine.center())?;
    write_json(
        &work.join(format!("scout-{seed}.json")),
        &json!({
            "version": VERSION, "initialization": seed, "recipe": recipe, "report": report, "trace": search.trace,
            "logits": SCOUT * bank.rows().count(), "seconds": started.elapsed().as_secs_f64(),
        }),
    )
}

fn run_arm(work: &Path, job: Job, bank: &Bank) -> Result<()> {
    let started = Instant::now();
    let address = generate(Distribution::ArchitectureAware, job.seed);
    let stem = job.name();
    let fit = if job.kind == Kind::Discovery {
        Some(read_vector(
            &work.join(format!("scout-{}.f32le", job.seed)),
        )?)
    } else {
        None
    };
    let basis = match job.kind {
        Kind::Full => Basis::full(),
        _ => Basis::partition(792_000 + job.seed, job.dimension, fit.as_deref()),
    };
    let basis_seconds = started.elapsed().as_secs_f64();
    let mut state = Search::new(bank, &address, &basis)?;
    let recipe = config(791_000 + job.seed, job.dimension);
    let mut engine = Engine::new(recipe.clone(), vec![0.0; job.dimension].into())?;
    let scout: Value =
        serde_json::from_slice(&fs::read(work.join(format!("scout-{}.json", job.seed)))?)?;
    let initial: Trial = serde_json::from_value(scout["trace"][0].clone())?;
    assert_eq!(initial.id, address.model_id());
    state.best = Some(Winner {
        trial: initial.clone(),
        address: address.clone(),
        coefficients: engine.center().into(),
    });
    let mut rounds = Vec::new();
    for iteration in 1..=ROUNDS {
        let report = step(&mut engine, &mut state)?;
        state.evaluate(engine.center())?;
        let center = state.trace.last().unwrap();
        let best = &state.best.as_ref().unwrap().trial;
        rounds.push(json!({
            "iteration":iteration, "evaluations":SCOUT + state.trace.len(), "report":report,
            "center_id":center.id, "best_id":best.id, "best_combined":best.combined, "best_raw_exact":best.raw_exact,
        }));
    }
    assert_eq!(SCOUT + state.trace.len(), BUDGET);
    let born = state
        .trace
        .iter()
        .map(|t| t.id.as_str())
        .collect::<BTreeSet<_>>();
    let paid_ids = born
        .into_iter()
        .chain(
            scout["trace"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["id"].as_str().unwrap()),
        )
        .collect::<BTreeSet<_>>();
    let best = state.best.unwrap();
    let rows = bank.rows().count();
    let bytes = bank.rows().map(|row| row.prompt.len()).sum::<usize>();
    let directory = work.join("search");
    fs::write(
        directory.join(format!("{stem}.babel")),
        best.address.to_file(),
    )?;
    write_vector(&directory.join(format!("{stem}.f32le")), &best.coefficients)?;
    write_json(
        &directory.join(format!("{stem}.json")),
        &json!({
            "version":VERSION, "initialization":job.seed, "kind":job.kind.name(), "dimension":job.dimension,
            "root":initial, "recipe":recipe, "noise_version":NOISE_VERSION,
            "basis_seed":792_000 + job.seed, "basis_digest":basis.digest, "basis_fallback_columns":basis.fallback_columns,
            "basis_seconds":basis_seconds, "seconds":started.elapsed().as_secs_f64(), "workspace_bytes":engine.memory_bytes(),
            "discovery_evaluations":BUDGET, "logical_logits":BUDGET * rows, "logical_prompt_bytes":BUDGET * bytes,
            "shared_scout_evaluations":SCOUT, "arm_transformer_calls":state.trace.len() * rows,
            "unique_paid_addresses":paid_ids.len(), "rounds":rounds, "trace":state.trace, "best":best.trial,
        }),
    )
}

fn parallel<T: Sync>(
    items: &[T],
    workers: usize,
    run: impl Fn(&T) -> Result<()> + Sync,
) -> Result<()> {
    if !(1..=10).contains(&workers) {
        return Err("Use one to ten trial workers.".into());
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(items.len()))
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                        run(item)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "Experiment W trial worker failed.")??;
        }
        Ok(())
    })
}

pub(super) fn run(work: &Path, workers: usize, seeds: &[u64]) -> Result<()> {
    fs::create_dir_all(work.join("search"))?;
    let bank = discovery();
    parallel(seeds, workers, |seed| scout(work, *seed, &bank))?;
    let all = jobs(seeds);
    let split = all.partition_point(|job| job.kind != Kind::Discovery);
    for phase in [&all[..split], &all[split..]] {
        parallel(phase, workers, |job| run_arm(work, *job, &bank))?;
    }
    Ok(())
}

pub(super) fn validate(work: &Path, workers: usize, seeds: &[u64]) -> Result<()> {
    let bank = validation(VALIDATION_SEED)?;
    parallel(&jobs(seeds), workers, |job| {
        let stem = job.name();
        let directory = work.join("search");
        let mode = read_address(&directory.join(format!("{stem}.babel")))?;
        let mut evaluator = Evaluator::new(&bank, &mode, false);
        let scores = evaluator.score(&decoded_center(&mode))?;
        write_json(
            &directory.join(format!("{stem}.validation.json")),
            &json!({
                "id":mode.model_id(), "raw_exact":scores.raw_exact, "combined":scores.combined,
                "seed":VALIDATION_SEED, "logits":bank.rows().count(),
            }),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_is_unit_norm_and_keeps_the_anchor_at_zero_coefficients() {
        let draft = vec![0.0; P];
        let random = Basis::partition(792_226, 16, None);
        let fallback = Basis::partition(792_226, 16, Some(&draft));
        assert_eq!(fallback.fallback_columns, 16);
        assert_eq!(random.digest, fallback.digest);
        let mut norms = [0.0_f64; 16];
        for &(j, v) in &random.rows {
            norms[usize::from(j)] += f64::from(v).powi(2);
        }
        assert!(norms.iter().all(|n| (*n - 1.0).abs() < 1e-6));
        let mut got = vec![0.0; P];
        random.expand(&vec![0.25; P], &[0.0; 16], &mut got);
        assert!(got.iter().all(|&x| x == 0.25));
    }
}
