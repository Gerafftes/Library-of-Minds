//! Native Q8 inference and matched mutation probes for Experiment Q.

use mind_engine::VOCAB_SIZE;
use mind_engine::babel::{BabelAddress, BabelMind};
use mind_engine::benchmark::retrieval::{Bank, fitness, preflight};
use mind_engine::guided::frozen_core::Benchmark;
use mind_engine::research_weights::{
    Distribution, MutationConfig, MutationMethod, generate, mutate,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::error::Error;
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize)]
struct Member {
    name: String,
    cohort: String,
    model_id: String,
}

struct Suite {
    task: Benchmark,
    bank: &'static str,
    data: Bank,
}

fn emit(value: &impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn suites() -> Vec<Suite> {
    use Benchmark::*;
    [Character, Retrieval]
        .into_iter()
        .flat_map(|task| {
            [
                Suite {
                    task,
                    bank: "discovery",
                    data: Bank::discovery(task, preflight::DISCOVERY_SEED),
                },
                Suite {
                    task,
                    bank: "validation",
                    data: Bank::validation(task, preflight::VALIDATION_SEED),
                },
            ]
        })
        .chain([Suite {
            task: Character,
            bank: "position_probe",
            data: Bank::character_position_probe(preflight::VALIDATION_SEED),
        }])
        .collect()
}

fn controls(suite: &Suite) -> Result<()> {
    use preflight::Control::*;
    let choices = [
        ("constant_A", Constant(b'A')),
        ("constant_B", Constant(b'B')),
        ("constant_C", Constant(b'C')),
        ("constant_D", Constant(b'D')),
        ("constant_invalid", Constant(0)),
        ("first_value", FirstValue),
        ("fixed_position", FixedPosition),
        ("uppercase_query", UppercaseQuery),
        ("oracle", Oracle),
    ];
    for (name, control) in choices {
        if control == UppercaseQuery && suite.task == Benchmark::Character {
            continue;
        }
        let guesses = if control == FixedPosition && suite.task == Benchmark::Character {
            suite
                .data
                .rows()
                .map(|row| row.prompt.as_bytes()[row.prompt.len() - 2])
                .collect()
        } else {
            preflight::control_predictions(&suite.data, control, preflight::CONTROL_SEED)?
        };
        let mut guesses = guesses.into_iter();
        let (scores, _) = fitness::score_logits(&suite.data, |_| {
            let mut logits = [0.0; VOCAB_SIZE];
            logits[usize::from(guesses.next().expect("one guess per row"))] =
                libm::log(255.0 * 99.0) as f32;
            logits
        });
        emit(
            &json!({"task":suite.task, "bank":suite.bank, "cohort":"control", "name":name, "scores":scores}),
        )?;
    }
    Ok(())
}

fn member(
    root: &Path,
    suites: &[Suite],
    item: &Member,
    mutation_slot: Option<usize>,
) -> Result<()> {
    let address = BabelAddress::from_file(&fs::read(
        root.join("models").join(format!("{}.babel", item.name)),
    )?)?;
    if address.model_id() != item.model_id {
        return Err(format!("Q8 identity mismatch for {}.", item.name).into());
    }
    let mind = BabelMind::new(address.clone());
    let eligible = |s: &Suite| {
        s.bank == "discovery" || (s.bank == "validation" && s.task == Benchmark::Character)
    };
    let mut parent_predictions = Vec::new();
    for suite in suites {
        let (scores, predictions) = fitness::evaluate(&suite.data, &mind);
        emit(
            &json!({"task":suite.task, "bank":suite.bank, "cohort":item.cohort,
            "name":item.name, "model_id":item.model_id, "scores":scores}),
        )?;
        if mutation_slot.is_some() && eligible(suite) {
            parent_predictions.push((suite, predictions));
        }
    }
    if let Some(slot) = mutation_slot {
        let config = MutationConfig {
            method: MutationMethod::Single,
            strength: 1,
            max_changes: 1,
            ..MutationConfig::default()
        };
        for i in 0..4 {
            let seed = 744000 + 4 * slot as u64 + i;
            let (mutated, edits) = mutate(&address, &config, seed)?;
            assert_eq!(edits.len(), 1);
            assert_eq!(edits[0].before.abs_diff(edits[0].after), 1);
            let mind = BabelMind::new(mutated);
            for (suite, parent) in &parent_predictions {
                let (scores, predictions) = fitness::evaluate(&suite.data, &mind);
                let flips = predictions
                    .iter()
                    .zip(parent)
                    .filter(|(a, b)| a != b)
                    .count();
                emit(
                    &json!({"task":suite.task, "bank":suite.bank, "cohort":item.cohort,
                    "name":item.name, "parent_id":item.model_id, "model_id":mind.model_id(),
                    "mutation_seed":seed, "edits":edits, "greedy_flips":flips, "scores":scores}),
                )?;
            }
        }
    }
    Ok(())
}

fn run(manifest: &Path, workers: usize) -> Result<()> {
    if !(1..=8).contains(&workers) {
        return Err("Choose one to eight workers.".into());
    }
    let data: Value = serde_json::from_slice(&fs::read(manifest)?)?;
    let entries: Vec<Member> = serde_json::from_value(data["models"].clone())?;
    let root = manifest.parent().unwrap();
    let suites = suites();
    let mut selected = Vec::new();
    for cohort in ["random", "evolution", "map_elites", "character_reference"] {
        let mut members: Vec<_> = entries
            .iter()
            .filter(|item| item.cohort == cohort)
            .collect();
        members.sort_by_key(|item| &item.name);
        if members.len() < 3 {
            return Err(format!("Expected at least three members in {cohort}.").into());
        }
        selected.extend(members[..3].iter().map(|item| item.name.as_str()));
    }
    emit(
        &json!({"fitness_version":fitness::VERSION, "dataset_version":mind_engine::benchmark::retrieval::VERSION}),
    )?;
    for suite in &suites {
        controls(suite)?;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(item) = entries.get(next.fetch_add(1, Ordering::Relaxed)) {
                        member(
                            root,
                            &suites,
                            item,
                            selected.iter().position(|&name| name == item.name),
                        )?;
                    }
                    Ok(())
                })
            })
            .collect();
        for worker in handles {
            worker.join().map_err(|_| "Fitness worker panicked.")??;
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, partition] if cmd == "character-bank" => {
            let bank = match partition.as_str() {
                "training" => Bank::reference_training(Benchmark::Character, 74001),
                "discovery" => Bank::discovery(Benchmark::Character, preflight::DISCOVERY_SEED),
                _ => return Err("Choose training or discovery.".into()),
            };
            emit(&bank)
        }
        [cmd, distribution, seed, path] if cmd == "sample" => {
            let distribution: Distribution = serde_json::from_value(json!(distribution))?;
            let address = generate(distribution, seed.parse()?);
            fs::write(path, address.to_file())?;
            Ok(())
        }
        [cmd, manifest, workers] if cmd == "run" => run(Path::new(manifest), workers.parse()?),
        _ => Err(
            "Use character-bank PARTITION, sample DISTRIBUTION SEED PATH, or run MANIFEST WORKERS."
                .into(),
        ),
    }
}
