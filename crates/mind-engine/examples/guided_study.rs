use mind_engine::{
    babel::{BabelAddress, BabelMind},
    benchmark::{
        Family, inference_budget,
        v2::{self, Partition, Suite},
    },
    evolution::{Archive, Config, Method, Session},
    guided::{
        Fitness, GuidedConfig,
        reference::Reference,
        sensitivity::{self, Intervention},
    },
    research_weights::{Distribution, MutationConfig, generate},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

const SEEDS: [u32; 5] = [7, 73, 733, 7333, 73333];
const METHODS: [Method; 4] = [
    Method::Random,
    Method::Evolution,
    Method::AdaptiveHill,
    Method::AdaptiveEvolution,
];
const DISCOVERY_SEED: u32 = 6301;
const DISCOVERY_ROUNDS: u32 = 8;
const TEST_ROUNDS: u32 = 64;
const H_SEED: u32 = v2::SECOND_INDEPENDENT_BANK | 6801;

fn suite(family: Family, partition: Partition, seed: u32, rounds: u32) -> Suite {
    Suite {
        family,
        partition,
        seed,
        rounds,
    }
}

fn save(path: &Path, value: &impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = File::create_new(path)?;
    serde_json::to_writer(&mut file, value)?;
    writeln!(file)?;
    Ok(())
}

fn config(method: Method, seed: u32, max_calls: u32) -> Config {
    Config {
        method,
        seed,
        max_calls,
        distribution: Distribution::Uniform,
        benchmark_seed: DISCOVERY_SEED,
        rounds: DISCOVERY_ROUNDS,
        population: 8,
        parents: 2,
        elites: 1,
        immigrants: 0.125,
        generations: 100_000,
        patience: 0,
        memory_mib: 64,
        time_ms: 3_600_000,
        mutation: MutationConfig {
            max_changes: 5414,
            ..Default::default()
        },
        guided: Some(GuidedConfig {
            families: vec![Family::Character],
            fitness: Fitness::Likelihood,
            constant_penalty: 0.0,
            reference: None,
        }),
        ..Default::default()
    }
}

fn search(
    out: &Path,
    runtime: &str,
    requested: &[u32],
    pilot: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let discovery = suite(
        Family::Character,
        Partition::Discovery,
        DISCOVERY_SEED,
        DISCOVERY_ROUNDS,
    )
    .tasks()?;
    let cost = inference_budget(&discovery);
    let budgets: Vec<_> = requested
        .iter()
        .map(|budget| budget / cost * cost)
        .collect();
    if budgets.first().is_none_or(|&b| b == 0) || budgets.windows(2).any(|p| p[0] >= p[1]) {
        return Err("Provide increasing budgets that each allow a complete candidate.".into());
    }
    let comparisons = (METHODS.len() * SEEDS.len() * 3) as u32;
    let independent = [
        Partition::Validation,
        Partition::Interpolation,
        Partition::Extrapolation,
    ]
    .map(|partition| suite(Family::Character, partition, H_SEED, TEST_ROUNDS));
    let independent_tasks = independent
        .iter()
        .map(|s| s.tasks())
        .collect::<Result<Vec<_>, _>>()?;
    v2::assert_disjoint(
        std::iter::once(discovery.as_slice()).chain(independent_tasks.iter().map(Vec::as_slice)),
    )?;
    for s in independent {
        v2::preflight(s, comparisons)?;
    }
    fs::create_dir(out)?;
    save(
        &out.join("search-design.json"),
        &json!({
            "engine_version": "guided-research-engine-v2", "runtime": runtime,
            "methods": METHODS, "pilot": pilot, "seeds": SEEDS,
            "requested_calls": requested, "complete_suite_budgets": budgets,
            "discovery": suite(Family::Character, Partition::Discovery, DISCOVERY_SEED, DISCOVERY_ROUNDS),
            "logits_per_candidate": cost,
        }),
    )?;
    let mut milestones = Vec::<Value>::new();
    for seed in SEEDS.into_iter().take(if pilot { 1 } else { SEEDS.len() }) {
        for method in METHODS {
            let config = config(method, seed, *budgets.last().unwrap());
            let mut session = Session::new(config, vec![])?;
            let timer = Instant::now();
            let elapsed = || timer.elapsed().as_millis() as u32;
            for &budget in &budgets {
                while !session.stopped() && session.progress().work.inference_calls < budget {
                    session.step(elapsed())?;
                }
                session.update_elapsed(elapsed());
                let progress = session.progress();
                milestones.push(json!({
                    "seed": seed, "method": method, "budget": budget, "work": progress.work,
                    "best": progress.best, "winner_id": session.best_address().map(BabelAddress::model_id),
                    "operator_counts": progress.operator_counts, "stop_reason": progress.stop_reason,
                }));
            }
            let archive = session.finish(runtime.into())?;
            if !pilot {
                save(&out.join(format!("{method:?}-{seed}.json")), &archive)?;
            }
            eprintln!(
                "{method:?} seed {seed}: {} calls in {} ms",
                archive.work.inference_calls, archive.work.elapsed_ms
            );
            if archive.work.inference_calls != *budgets.last().unwrap() {
                return Err(
                    "A resource cap prevented a complete paired trial. Replan from the pilot."
                        .into(),
                );
            }
        }
    }
    save(&out.join("milestones.json"), &milestones)
}

fn generalization(search_dir: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut frozen = Vec::new();
    for seed in SEEDS {
        for method in METHODS {
            let text = fs::read_to_string(search_dir.join(format!("{method:?}-{seed}.json")))?;
            let archive = Archive::from_json(&text)?;
            if archive.config.seed != seed
                || archive.config.method != method
                || archive.guided_assessment.is_some()
            {
                return Err(
                    "Search archive disagrees with the prespecified finalist selection.".into(),
                );
            }
            frozen.push((seed, method, archive));
        }
    }
    let comparisons = (frozen.len() * 3) as u32;
    fs::create_dir(out)?;
    save(
        &out.join("frozen-design.json"),
        &json!({
            "seed": H_SEED, "rounds": TEST_ROUNDS, "comparisons": comparisons,
            "selection": "every method and seed's final discovery winner; ties by canonical model ID",
            "alpha": 0.01 / f64::from(comparisons),
            "criteria": "positive stronger-baseline and shuffled advantage with both corrected bounds",
            "finalists": frozen.iter().map(|(seed, method, a)| json!([seed, method, a.records[a.winner.unwrap()].id])).collect::<Vec<_>>(),
        }),
    )?;
    for (seed, method, mut archive) in frozen {
        let start = Instant::now();
        let assessment = archive.assess_guided(H_SEED, TEST_ROUNDS, comparisons, false)?;
        save(
            &out.join(format!("{method:?}-{seed}.json")),
            &json!({
                "seed": seed, "method": method, "elapsed_ms": start.elapsed().as_millis() as u64,
                "assessment": assessment,
            }),
        )?;
    }
    Ok(())
}

fn sensitivity(
    dir: &Path,
    search_dir: &Path,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir(out)?;
    let donor = BabelAddress::from_file(&fs::read(dir.join("character.babel"))?)?;
    let control = generate(Distribution::Uniform, 7);
    let archive = Archive::from_json(&fs::read_to_string(
        search_dir.join("AdaptiveEvolution-7.json"),
    )?)?;
    let evolved = archive.restore(archive.winner.ok_or("Missing winner.")?)?;
    let discovery = suite(
        Family::Character,
        Partition::Discovery,
        DISCOVERY_SEED,
        DISCOVERY_ROUNDS,
    )
    .tasks()?;
    let copy = suite(
        Family::Copy,
        Partition::Discovery,
        DISCOVERY_SEED,
        DISCOVERY_ROUNDS,
    )
    .tasks()?;
    v2::assert_disjoint([discovery.as_slice(), copy.as_slice()])?;
    let mut raw = Vec::new();
    let start = Instant::now();
    for (origin, parent) in [
        ("gradient_trained_q8", &donor),
        ("random", &control),
        ("adaptive_evolution", &evolved),
    ] {
        let parent = BabelMind::new(parent.clone());
        let before = [&discovery, &copy].map(|s| v2::evaluate_discovery(&parent, s));
        let mut arms = Vec::new();
        for group in sensitivity::GROUPS
            .into_iter()
            .chain(["blocks.layers.0.linear1.weight", "byte_head.weight"])
        {
            for intervention in [
                Intervention::Coordinate,
                Intervention::Block,
                Intervention::Zero,
                Intervention::Reset,
                Intervention::Transplant,
            ] {
                if origin == "gradient_trained_q8"
                    && matches!(intervention, Intervention::Transplant)
                {
                    continue;
                }
                let (child, changed) =
                    sensitivity::apply(parent.address(), group, intervention, 1701, Some(&donor))?;
                let child = BabelMind::new(child);
                let after = [&discovery, &copy].map(|s| v2::evaluate_discovery(&child, s));
                arms.push(json!({"group": group, "intervention": intervention, "changed": changed, "after": after}));
            }
        }
        raw.push(json!({"origin": origin, "address": parent.address().to_hex(), "before": before, "arms": arms}));
    }
    save(
        &out.join("interventions.json"),
        &json!({
            "version": sensitivity::VERSION, "seed": 1701, "discovery_seed": DISCOVERY_SEED,
            "elapsed_ms": start.elapsed().as_millis() as u64, "parents": raw,
        }),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut output = io::stdout().lock();
    match args.as_slice() {
        [cmd, spec] if cmd == "dataset" => {
            let suite: Suite = serde_json::from_str(spec)?;
            serde_json::to_writer(&mut output, &suite.tasks()?)?;
        }
        [cmd, spec, comparisons] if cmd == "preflight" => {
            let suite: Suite = serde_json::from_str(spec)?;
            serde_json::to_writer(&mut output, &v2::preflight(suite, comparisons.parse()?)?)?;
        }
        [cmd, file, spec, comparisons] if cmd == "reference" => {
            let suite: Suite = serde_json::from_str(spec)?;
            let file = fs::read(file)?;
            let comparisons = comparisons.parse()?;
            let result = if file.starts_with(mind_engine::babel::FILE_MAGIC) {
                let mind = BabelMind::new(BabelAddress::from_file(&file)?);
                v2::assess(&mind, suite, comparisons)?
            } else {
                Reference::from_safetensors(&file)?.assess(suite, comparisons)?
            };
            serde_json::to_writer(&mut output, &result)?;
        }
        [cmd, file, prompt, max_bytes] if cmd == "reference-parity" => {
            let file = fs::read(file)?;
            let depth = max_bytes.parse()?;
            let parity = if file.starts_with(mind_engine::babel::FILE_MAGIC) {
                let address = BabelAddress::from_file(&file)?;
                let mind = BabelMind::new(address);
                json!({"model_id": mind.model_id(), "logits": mind.forward(prompt.as_bytes())?.last().map(|logits| logits.as_slice()),
                    "greedy": mind.generate_text(prompt, depth, false)})
            } else {
                let reference = Reference::from_safetensors(&file)?;
                json!({"fp32_weight_hash": reference.provenance.fp32_weight_hash,
                    "q8_id": reference.q8().model_id(), "logits": reference.forward(prompt.as_bytes())?.last().map(|logits| logits.as_slice()),
                    "greedy": reference.generate(prompt, depth)})
            };
            serde_json::to_writer(&mut output, &parity)?;
        }
        [cmd, out, runtime, budgets] if matches!(cmd.as_str(), "pilot" | "search") => {
            let budgets = budgets.split(',').map(str::parse).collect::<Result<Vec<_>, _>>()?;
            search(Path::new(out), runtime, &budgets, cmd == "pilot")?;
        }
        [cmd, search, out] if cmd == "generalization" => generalization(Path::new(search), Path::new(out))?,
        [cmd, references, search, out] if cmd == "sensitivity" => sensitivity(Path::new(references), Path::new(search), Path::new(out))?,
        _ => return Err("Use dataset, preflight, reference, reference-parity, pilot, search, generalization, or sensitivity. See docs/guided-discovery.md.".into()),
    }
    Ok(())
}
