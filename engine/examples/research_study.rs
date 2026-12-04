//! Reproduce experiments A–C. Each trial also emits an importable browser archive.
use mind_engine::benchmark::Family;
use mind_engine::evolution::{Archive, Config, Method, Session};
use mind_engine::research_cohort::describe;
use mind_engine::research_weights::Distribution;
use serde::Serialize;
use serde_json::{Value, json};
use std::fs::{File, create_dir_all};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer(&mut out, value)?;
    out.flush()?;
    Ok(())
}

fn run(config: Config, runtime: &str) -> Result<Archive, String> {
    let mut session = Session::new(config, vec![])?;
    let start = Instant::now();
    while !session.stopped() {
        session.step(start.elapsed().as_millis() as u32)?;
    }
    session.update_elapsed(start.elapsed().as_millis() as u32);
    session.finish(runtime.into())
}

fn summary(tag: &str, file: &str, a: &Archive) -> Value {
    let n = a.records.len() as f64;
    let d = a.discovery.as_ref().unwrap();
    json!({"experiment":tag,"archive":file,"method":a.config.method,"distribution":a.config.distribution,
        "seed":a.config.seed,"work":a.work,"stop":a.stop_reason,"winner_id":d.model_id,
        "mean_candidate_logp":a.records.iter().map(|r|r.score.mean_log_probability).sum::<f64>()/n,
        "mean_candidate_exact":a.records.iter().map(|r|r.score.exact_rate).sum::<f64>()/n,
        "models_with_any_exact":a.records.iter().filter(|r|r.score.exact_rate>0.).count(),
        "best_logp":d.mean_log_probability,"winner_discovery_exact":d.exact_rate,
        "first_logp":a.records[0].score.mean_log_probability,"history":a.history})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [mode, directory, hardware] = args.as_slice() else {
        return Err("Usage: research_study pilot|study OUTPUT_DIR HARDWARE_DESCRIPTION".into());
    };
    let out = PathBuf::from(directory);
    create_dir_all(&out)?;
    let runtime = format!(
        "native/release {} {} · {}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        hardware
    );
    let common = Config {
        family: Family::Character,
        benchmark_seed: 31,
        rounds: 1,
        population: 8,
        parents: 2,
        elites: 1,
        generations: 100_000,
        patience: 0,
        max_calls: 96,
        time_ms: 600_000,
        distribution: Distribution::Uniform,
        ..Config::default()
    };
    if mode == "pilot" {
        let pilot = run(
            Config {
                max_calls: 32,
                ..common
            },
            &runtime,
        )?;
        println!("{}", serde_json::to_string(&pilot.work)?);
        write_json(&out.join("pilot.json"), &pilot)?;
        return Ok(());
    }
    if mode != "study" {
        return Err("Use pilot or study.".into());
    }
    let mut trials = vec![];
    let mut add = |tag: &str, config: Config| -> Result<(), Box<dyn std::error::Error>> {
        let archive = run(config, &runtime)?;
        if archive.work.inference_calls != archive.config.max_calls {
            return Err(format!("Incomplete discovery budget: {:?}", archive.work).into());
        }
        let file = format!("trial-{:02}.json", trials.len() + 1);
        let mut row = summary(tag, &file, &archive);
        if tag == "A" {
            row["associations"] = describe(&archive)?;
        }
        write_json(&out.join(&file), &archive)?;
        println!(
            "{tag} {:?} {:?} seed {}: {} models, {} ms",
            archive.config.method,
            archive.config.distribution,
            archive.config.seed,
            archive.work.models,
            archive.work.elapsed_ms
        );
        trials.push(row);
        Ok(())
    };
    for seed in [7, 73, 733] {
        for distribution in [
            Distribution::Uniform,
            Distribution::Seeded,
            Distribution::ArchitectureAware,
            Distribution::Sparse,
            Distribution::LayerSpecific,
            Distribution::V1,
        ] {
            let method = if distribution == Distribution::Uniform {
                Method::Random
            } else {
                Method::Structured
            };
            add(
                "A",
                Config {
                    method,
                    distribution,
                    seed,
                    max_calls: 2000,
                    ..common.clone()
                },
            )?;
        }
        for method in [
            Method::Random,
            Method::Structured,
            Method::Hill,
            Method::Evolution,
        ] {
            let distribution = if method == Method::Structured {
                Distribution::ArchitectureAware
            } else {
                Distribution::Uniform
            };
            add(
                "B",
                Config {
                    method,
                    distribution,
                    seed,
                    ..common.clone()
                },
            )?;
        }
    }
    // Every finalist is already selected and saved before any validation or test example is opened.
    let finalists = trials.len() as u32;
    let mut screening = Vec::new();
    for row in &mut trials {
        let filename = row["archive"].as_str().unwrap().to_owned();
        let mut archive: Archive =
            serde_json::from_reader(BufReader::new(File::open(out.join(&filename))?))?;
        let mut initial = archive.clone();
        let initial_assessment = initial.assess(16, finalists)?;
        screening.push(json!({"archive":filename,"assessment":initial_assessment}));
        let a = archive.assess_with_seed(32, finalists, 41)?;
        for (old, new) in [
            (&initial_assessment.validation, &a.validation),
            (&initial_assessment.held_out, &a.held_out),
        ] {
            assert!(old.examples.iter().all(|previous| {
                new.examples.iter().all(|fresh| {
                    previous.task.prompt != fresh.task.prompt
                        && previous.task.target != fresh.task.target
                })
            }));
        }
        row["C"] = json!({"validation_exact":a.validation.exact_rate,"test_exact":a.held_out.exact_rate,
            "test_logp":a.held_out.mean_log_probability,"constant":a.held_out.constant_exact_rate,"random":a.held_out.random_exact_rate,
            "shuffled":a.held_out.shuffled_exact_rate,"confirmed":a.confirmed,"finalists":a.finalists,
            "validation_calls":a.validation.inference_calls,"test_calls":a.held_out.inference_calls});
        let staging = out.join(format!("{filename}.assessed"));
        write_json(&staging, &archive)?;
        std::fs::rename(staging, out.join(&filename))?;
    }
    write_json(&out.join("initial-screen.json"), &screening)?;
    write_json(
        &out.join("study.json"),
        &json!({"format":"library-of-minds-study-v1","runtime":runtime,"trials":trials}),
    )?;
    Ok(())
}
