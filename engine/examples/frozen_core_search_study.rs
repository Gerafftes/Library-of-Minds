//! Native Phase 7.2 pilot, paired search runs, and frozen assessments.

use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use mind_engine::evolution::{Archive, Config, FrozenCoreConfig, Method, Score, Session, Work};
use mind_engine::guided::FrozenCoreFitness as Fitness;
use mind_engine::guided::frozen_core::Benchmark;
use mind_engine::guided::parameter_mask::{MutationSize, Scope};
use mind_engine::research_weights::Distribution;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;

#[path = "support/frozen_assessment.rs"]
mod assessment;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DESIGN: &str = "frozen-core-search-study-v1";
const SEEDS: [&str; 6] = ["226", "7", "73", "733", "7333", "73333"];
const DISCOVERY_SEED: u32 = 7211;
const SEARCH_SEED: u32 = 72001;
const SECOND_SEARCH: u32 = 72002;
const TEST_SEED: u32 = 7281;
const TAGS: u32 = 64;
const CALLS: u32 = 48;
const SCOPES: [Scope; 3] = [Scope::FullModel, Scope::FrozenCore, Scope::OutputOnly];
const TASKS: [Benchmark; 2] = [Benchmark::Character, Benchmark::Retrieval];
const SIZES: [MutationSize; 2] = [MutationSize::Absolute { count: 17 }, MutationSize::Relative];

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Trial {
    id: String,
    group: String,
    config: Config,
    budgets: Vec<u32>,
}

#[derive(Serialize, Deserialize)]
struct Plan {
    version: String,
    git_commit: String,
    runtime: String,
    test_seed: u32,
    test_tags: u32,
    finalist_rule: String,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
struct Milestone {
    calls: u32,
    model_id: String,
    score: Score,
    work: Work,
    elapsed_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Threshold {
    metric: String,
    value: f64,
    first_calls: Option<u32>,
    first_model: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Outcome {
    trial: Trial,
    milestones: Vec<Milestone>,
    thresholds: Vec<Threshold>,
    seconds: f64,
    stop: String,
}

fn write(path: &Path, object: &impl Serialize) -> Result<()> {
    let temp = path.with_extension("partial");
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    let mut buffer = BufWriter::new(file);
    serde_json::to_writer(&mut buffer, object)?;
    buffer.write_all(b"\n")?;
    buffer.flush()?;
    fs::rename(temp, path)?;
    Ok(())
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

fn task_name(task: Benchmark) -> &'static str {
    match task {
        Benchmark::Character => "character",
        Benchmark::Retrieval => "retrieval",
    }
}

fn scope_name(scope: Scope) -> &'static str {
    match scope {
        Scope::FullModel => "full",
        Scope::FrozenCore => "frozen",
        Scope::OutputOnly => "output",
    }
}

fn size_name(size: MutationSize) -> &'static str {
    match size {
        MutationSize::Absolute { .. } => "absolute",
        MutationSize::Relative => "relative",
    }
}

fn make_trial(task: Benchmark, scope: Scope, seed: &str, group: &str, budgets: Vec<u32>) -> Trial {
    let config = Config {
        distribution: Distribution::Uniform,
        seed: SEARCH_SEED,
        benchmark_seed: DISCOVERY_SEED,
        rounds: CALLS / task.prompts_per_round(),
        population: 8,
        parents: 2,
        elites: 1,
        immigrants: 0.125,
        generations: 100_000,
        patience: 0,
        max_calls: *budgets.last().unwrap(),
        memory_mib: 64,
        time_ms: 3_600_000,
        frozen_core: Some(FrozenCoreConfig {
            scope,
            initialization_seed: seed.into(),
            benchmark: task,
            mutation_size: MutationSize::Relative,
            fitness: Fitness::Likelihood,
            cache_readout: true,
        }),
        ..Config::default()
    };
    Trial {
        id: format!("{}-{}-{seed}-{group}", task_name(task), scope_name(scope)),
        group: group.into(),
        config,
        budgets,
    }
}

fn thresholds(task: Benchmark) -> Vec<Threshold> {
    let mut values = vec![
        ("answer_mass", 0.5),
        ("conditional_accuracy", 0.5),
        ("correct_sensitivity", 0.25),
    ];
    values.extend(match task {
        Benchmark::Character => [("exact", 0.5), ("exact", 0.75)],
        Benchmark::Retrieval => [("pair_exact", 0.25), ("pair_exact", 0.5)],
    });
    values
        .into_iter()
        .map(|(metric, value)| Threshold {
            metric: metric.into(),
            value,
            first_calls: None,
            first_model: None,
        })
        .collect()
}

fn run_trial(dir: &Path, trial: Trial, runtime: &str) -> Result<(Archive, Outcome)> {
    let path = dir.join(&trial.id);
    if path.exists() {
        return Err(format!("The output already contains trial {}.", trial.id).into());
    }
    let start = Instant::now();
    let mut session = Session::new(trial.config.clone(), vec![])?;
    let task = trial.config.frozen_core.as_ref().unwrap().benchmark;
    let mut stages = thresholds(task);
    let mut milestones = Vec::new();
    let mut previous_calls = 0;
    while !session.stopped() {
        session.step(start.elapsed().as_millis() as u32)?;
        let progress = session.progress();
        let calls = progress.work.inference_calls;
        if calls == previous_calls {
            continue;
        }
        previous_calls = calls;
        let score = progress.best.unwrap();
        let metrics = score.frozen_core.as_ref().unwrap();
        for stage in stages
            .iter_mut()
            .filter(|stage| stage.first_calls.is_none())
        {
            let observed = match stage.metric.as_str() {
                "answer_mass" => metrics.answer_mass,
                "conditional_accuracy" => metrics.conditional_accuracy,
                "correct_sensitivity" => metrics.correct_sensitivity,
                "exact" => score.exact_rate,
                "pair_exact" => metrics.pair_exact.unwrap(),
                _ => unreachable!(),
            };
            if observed >= stage.value {
                stage.first_calls = Some(calls);
                stage.first_model = session.best_address().map(|a| a.model_id());
            }
        }
        if trial.budgets.contains(&calls) {
            milestones.push(Milestone {
                calls,
                model_id: session.best_address().unwrap().model_id(),
                score: score.clone(),
                work: progress.work.clone(),
                elapsed_seconds: start.elapsed().as_secs_f64(),
            });
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    session.update_elapsed((seconds * 1000.) as u32);
    let archive = session.finish(runtime.into())?;
    let out = Outcome {
        trial,
        milestones,
        thresholds: stages,
        seconds,
        stop: archive.stop_reason.clone(),
    };
    let pending = dir.join(format!(".{}-pending-{}", out.trial.id, std::process::id()));
    fs::create_dir(&pending)?;
    write(&pending.join("archive.json"), &archive)?;
    write(&pending.join("metrics.json"), &out)?;
    fs::rename(pending, path)?;
    Ok((archive, out))
}

fn pilot(dir: &Path, runtime: &str) -> Result<()> {
    fs::create_dir(dir)?;
    let budget = 1_000 / CALLS * CALLS;
    let mut timings = Vec::new();
    for task in TASKS {
        for scope in SCOPES {
            for size in SIZES {
                let mut trial = make_trial(task, scope, SEEDS[0], size_name(size), vec![budget]);
                trial.config.frozen_core.as_mut().unwrap().mutation_size = size;
                let (archive, outcome) = run_trial(dir, trial.clone(), runtime)?;
                if outcome.milestones.len() != 1 {
                    return Err("The pilot did not reach its logit budget.".into());
                }
                let m = &outcome.milestones[0];
                timings.push(json!({"id": trial.id, "seconds": outcome.seconds, "work": m.work, "mode": "main"}));
                if scope == Scope::OutputOnly && size == SIZES[0] {
                    trial.id.push_str("-uncached");
                    trial.config.frozen_core.as_mut().unwrap().cache_readout = false;
                    let (uncached, run) = run_trial(dir, trial, runtime)?;
                    if json!(uncached.records) != json!(archive.records)
                        || uncached.winner_hex != archive.winner_hex
                    {
                        return Err("The output-only cache changed the pilot results.".into());
                    }
                    timings.push(json!({"id": run.trial.id, "seconds": run.seconds, "work": uncached.work, "mode": "uncached"}));
                }
            }
        }
    }
    write(
        &dir.join("pilot.json"),
        &json!({"git_commit": revision()?, "runtime": runtime, "trials": timings}),
    )
}

fn revision() -> Result<String> {
    let result = Command::new("git").args(["rev-parse", "HEAD"]).output()?;
    if !result.status.success() {
        return Err("Run the study from a Git checkout to record the source revision.".into());
    }
    Ok(String::from_utf8(result.stdout)?.trim().to_owned())
}

fn plan(dir: &Path, requested: &str, runtime: &str) -> Result<()> {
    let budgets = requested
        .split(',')
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let budgets: Vec<_> = budgets.into_iter().map(|n| n / CALLS * CALLS).collect();
    if budgets.len() != 4
        || budgets[0] < CALLS
        || budgets[3] > 1_000_000
        || budgets.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(
            "Pass four increasing logit budgets. Each must fit a complete 48-prompt candidate."
                .into(),
        );
    }
    let mut trials = Vec::new();
    for task in TASKS {
        for seed in SEEDS {
            let limits = if SEEDS[..2].contains(&seed) {
                budgets.clone()
            } else {
                budgets[..3].to_vec()
            };
            for scope in SCOPES {
                for size in SIZES {
                    let mut trial = make_trial(task, scope, seed, size_name(size), limits.clone());
                    trial.config.frozen_core.as_mut().unwrap().mutation_size = size;
                    trials.push(trial);
                }
                let mut random = make_trial(task, scope, seed, "random", limits.clone());
                random.config.method = Method::Random;
                trials.push(random);
            }
            let mut j = make_trial(task, Scope::FrozenCore, seed, "combined", limits);
            let f = j.config.frozen_core.as_mut().unwrap();
            f.mutation_size = SIZES[0];
            f.fitness = Fitness::Combined;
            trials.push(j);
            let mut k = make_trial(
                task,
                Scope::FrozenCore,
                seed,
                "repeat",
                budgets[..3].to_vec(),
            );
            k.config.frozen_core.as_mut().unwrap().mutation_size = SIZES[0];
            k.config.seed = SECOND_SEARCH;
            trials.push(k);
        }
    }
    fs::create_dir(dir)?;
    fs::create_dir(dir.join("trials"))?;
    write(&dir.join("plan.json"), &Plan {
        version: DESIGN.into(), git_commit: revision()?, runtime: runtime.into(), test_seed: TEST_SEED,
        test_tags: TAGS, finalist_rule: "One winner per task, scope and method/size/fitness group at the common middle budget. Rank by discovery primary score, fitness, then lowest model ID. Exclude repeat runs. Freeze all IDs before testing.".into(), trials,
    })
}

fn read_plan(dir: &Path) -> Result<Plan> {
    let plan: Plan = read(&dir.join("plan.json"))?;
    if plan.version != DESIGN
        || plan.trials.is_empty()
        || plan.test_tags != TAGS
        || plan.test_seed != TEST_SEED
    {
        return Err("Unsupported or incomplete Phase 7.2 study plan.".into());
    }
    let mut names = std::collections::BTreeSet::new();
    for trial in &plan.trials {
        trial.config.validate()?;
        if !names.insert(&trial.id)
            || !trial
                .id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            || trial.config.frozen_core.is_none()
            || trial.budgets.len() < 3
            || trial.budgets.last() != Some(&trial.config.max_calls)
            || trial
                .budgets
                .iter()
                .any(|n| *n == 0 || !n.is_multiple_of(CALLS))
        {
            return Err("Invalid trial ID, configuration or budget in the study plan.".into());
        }
    }
    Ok(plan)
}

fn run(dir: &Path, workers: usize) -> Result<()> {
    let plan = read_plan(dir)?;
    let next = AtomicUsize::new(0);
    let trials = dir.join("trials");
    let runtime = format!("{} | study revision {}", plan.runtime, plan.git_commit);
    let limit = std::thread::available_parallelism()?.get();
    let start = Instant::now();
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..workers.max(1).min(limit))
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(trial) = plan.trials.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let output = trials.join(&trial.id);
                        if output.exists() {
                            let existing: serde_json::Value = read(&output.join("metrics.json"))?;
                            if existing["trial"] != json!(trial)
                                || !output.join("archive.json").is_file()
                                || existing["milestones"].as_array().map(Vec::len)
                                    != Some(trial.budgets.len())
                            {
                                return Err(format!(
                                    "Existing results differ from the plan for {}.",
                                    trial.id
                                )
                                .into());
                            }
                            continue;
                        }
                        let (archive, outcome) = run_trial(&trials, trial.clone(), &runtime)?;
                        if outcome.milestones.len() != trial.budgets.len() {
                            return Err(format!(
                                "{} stopped at {} calls: {}",
                                trial.id, archive.work.inference_calls, archive.stop_reason
                            )
                            .into());
                        }
                        println!(
                            "{} {} calls {:.2} s",
                            trial.id, archive.work.inference_calls, outcome.seconds
                        );
                    }
                    Ok(())
                })
            })
            .collect();
        for thread in threads {
            thread.join().map_err(|_| "A study worker panicked.")??;
        }
        Ok::<(), Box<dyn Error + Send + Sync>>(())
    })?;
    println!(
        "{} trials present. This invocation took {:.2} s.",
        plan.trials.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn parity() -> Result<()> {
    let mut cases = Vec::new();
    for benchmark in TASKS {
        for scope in SCOPES {
            for (method, cached) in [(Method::Evolution, true), (Method::Random, false)] {
                let mut trial = make_trial(benchmark, scope, SEEDS[0], "parity", vec![576]);
                trial.config.method = method;
                let settings = trial.config.frozen_core.as_mut().unwrap();
                settings.cache_readout = cached;
                settings.mutation_size = SIZES[0];
                settings.fitness = Fitness::Combined;
                let mut search = Session::new(trial.config, vec![])?;
                while !search.stopped() {
                    search.step(0)?;
                }
                let mut archive = search.finish("native parity".into())?;
                archive.assess_frozen_core(TEST_SEED, 2, 7, false)?;
                cases.push(archive);
            }
        }
    }
    serde_json::to_writer(std::io::stdout().lock(), &cases)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "parity" => parity(),
        [cmd, dir, runtime] if cmd == "pilot" => pilot(Path::new(dir), runtime),
        [cmd, dir, budgets, runtime] if cmd == "plan" => plan(Path::new(dir), budgets, runtime),
        [cmd, dir, workers] if cmd == "run" => run(Path::new(dir), workers.parse()?),
        [cmd, dir, refs] if cmd == "freeze" => assessment::freeze(Path::new(dir), Path::new(refs)),
        [cmd, dir] if cmd == "assess" => assessment::assess(Path::new(dir)),
        _ => Err("Use pilot <directory> <runtime>, plan <directory> <budgets> <runtime>, run <directory> <workers>, freeze <directory> <phase-7.1 archives>, or assess <directory>.".into()),
    }
}
