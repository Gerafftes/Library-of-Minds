use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use mind_engine::babel::{BabelAddress, BabelMind};
use mind_engine::behavior::{Config, Group, Independent, Limits, Method, Origin, Quality, Run};
use mind_engine::benchmark::Split;
use mind_engine::guided::frozen_core::{BANK_COUNT, Benchmark, Condition, Suite, assess_behavior};
use mind_engine::guided::parameter_mask::Scope;
use mind_engine::research_weights::{Distribution, generate};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const PLAN: &str = include_str!("../../../docs/results/phase7-3/plan.json");
const PHASE72: &str = "phase-7.2";
const PHASE71: &str = "phase-7.1";
const CALLS: u32 = 48;
const TASKS: [Benchmark; 2] = [Benchmark::Character, Benchmark::Retrieval];

#[derive(Deserialize)]
struct Plan {
    discovery: DiscoveryPlan,
    mapping: MappingPlan,
    search: SearchPlan,
    independent: TestPlan,
}

#[derive(Deserialize)]
struct DiscoveryPlan {
    seed: u32,
    character_rounds: u32,
    retrieval_rounds: u32,
}

impl DiscoveryPlan {
    fn suite(&self, benchmark: Benchmark) -> Suite {
        Suite {
            benchmark,
            split: Split::Discovery,
            condition: Condition::Base,
            seed: self.seed,
            rounds: match benchmark {
                Benchmark::Character => self.character_rounds,
                Benchmark::Retrieval => self.retrieval_rounds,
            },
        }
    }
}

#[derive(Deserialize)]
struct MappingPlan {
    distributions: Vec<Distribution>,
    seeds: Vec<u32>,
    pilot_models_per_seed: u32,
    main_models_per_seed: u32,
}

#[derive(Deserialize)]
struct SearchPlan {
    methods: Vec<Method>,
    scopes: Vec<Scope>,
    initialization_seeds: Vec<String>,
    large_tier_initialization_seeds: Vec<String>,
    search_seed: u32,
    distribution: Distribution,
    initial_population: u32,
    mutation_count: usize,
    mutation_strength: u8,
    requested_logit_budgets: [u32; 4],
}

#[derive(Deserialize)]
struct TestPlan {
    seed: u32,
    rounds: u32,
    diversity_bin_bands: Vec<[usize; 2]>,
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn write(path: &Path, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(BufWriter::new(fs::File::create(path)?), value)?;
    Ok(())
}

fn archive(path: &Path, run: &Run) -> Result<()> {
    fs::write(path, run.export()?)?;
    Ok(())
}

fn slug<T: Serialize>(value: T) -> String {
    serde_json::to_value(value)
        .unwrap()
        .as_str()
        .unwrap()
        .into()
}

fn parallel<T: Sync>(
    jobs: &[T],
    workers: usize,
    run: impl Fn(&T) -> Result<()> + Sync,
) -> Result<()> {
    if !(1..=16).contains(&workers) {
        return Err("Choose 1 to 16 study workers.".into());
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(jobs.len()))
            .map(|_| {
                scope.spawn(|| {
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if let Err(error) = run(job) {
                            next.store(jobs.len(), Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle.join().map_err(|_| "Study worker panicked.")??;
        }
        Ok(())
    })
}

fn search(plan: &Plan, root: &Path, pilot: bool, workers: usize) -> Result<()> {
    let study = &plan.search;
    let [first, _, middle, large] = study.requested_logit_budgets;
    let folder = root.join(if pilot { "search-pilot" } else { "search" });
    for name in ["milestones", "middle", "large"] {
        fs::create_dir_all(folder.join(name))?;
    }
    let seeds = if pilot {
        &study.initialization_seeds[..1]
    } else {
        &study.initialization_seeds
    };
    let mut jobs = Vec::new();
    for benchmark in TASKS {
        for &scope in &study.scopes {
            for &method in &study.methods {
                for seed in seeds {
                    jobs.push((
                        benchmark,
                        Config {
                            method,
                            scope,
                            initialization_seed: seed.clone(),
                            search_seed: study.search_seed,
                            distribution: study.distribution,
                            initial_population: study.initial_population,
                            mutation_count: study.mutation_count,
                            mutation_strength: study.mutation_strength,
                        },
                    ));
                }
            }
        }
    }
    parallel(&jobs, workers, |(benchmark, config)| {
        let target = if pilot {
            first
        } else if study
            .large_tier_initialization_seeds
            .contains(&config.initialization_seed)
        {
            large
        } else {
            middle
        };
        let benchmark = *benchmark;
        let name = format!(
            "{}-{}-{}-{}",
            slug(benchmark),
            slug(config.scope),
            slug(config.method),
            config.initialization_seed
        );
        let mut run = Run::search(
            plan.discovery.suite(benchmark),
            config.clone(),
            target,
            Limits::default(),
        )?;
        let mut milestones = Vec::<Value>::new();
        for requested in study
            .requested_logit_budgets
            .into_iter()
            .filter(|&value| value <= target)
        {
            let fitted = requested - requested % CALLS;
            while run.atlas().work.logical_calls < fitted {
                if !run.step()? {
                    return Err("Study stopped before its fitted budget.".into());
                }
            }
            milestones.push(json!({"requested": requested, "fitted": fitted,
                "view": serde_json::from_str::<Value>(&run.view()?)?}));
            if requested == middle || pilot {
                archive(&folder.join("middle").join(format!("{name}.json")), &run)?;
            } else if requested == large {
                archive(&folder.join("large").join(format!("{name}.json")), &run)?;
            }
        }
        write(
            &folder.join("milestones").join(format!("{name}.json")),
            &milestones,
        )?;
        Ok(())
    })
}

#[derive(Deserialize)]
struct PreviousSelection {
    entrants: Vec<PreviousEntrant>,
}

#[derive(Deserialize)]
struct PreviousEntrant {
    name: String,
    task: Benchmark,
    model_id: String,
    origin: Value,
}

impl PreviousEntrant {
    fn address(&self, source: &Path) -> Result<BabelAddress> {
        if self.name.is_empty()
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err("Invalid reference name.".into());
        }
        let bytes = fs::read(source.join(format!("{}.babel", self.name)))?;
        let address = BabelAddress::from_file(&bytes)?;
        if address.model_id() != self.model_id {
            return Err(format!("Published model ID differs for {}.", self.name).into());
        }
        Ok(address)
    }

    fn is_trained(&self) -> bool {
        self.origin["source"] == "trained"
    }

    fn group(&self) -> Group {
        if self.is_trained() {
            Group::TrainedReference
        } else if self.name.contains("-frozen-") {
            Group::FrozenCore
        } else if self.name.contains("-output-") {
            Group::OutputOnly
        } else {
            Group::Evolved
        }
    }
}

fn references(source: &Path) -> Result<PreviousSelection> {
    let selection: PreviousSelection = read(&source.join("selection.json"))?;
    if selection.entrants.len() != 56
        || selection
            .entrants
            .iter()
            .filter(|model| model.is_trained())
            .count()
            != 36
    {
        return Err("Expected the published Phase 7.2 selection with 36 trained controls.".into());
    }
    Ok(selection)
}

fn mapping(plan: &Plan, root: &Path, source: &Path, pilot: bool, workers: usize) -> Result<()> {
    let folder = root.join(if pilot { "mapping-pilot" } else { "mapping" });
    fs::create_dir_all(&folder)?;
    let count = if pilot {
        plan.mapping.pilot_models_per_seed
    } else {
        plan.mapping.main_models_per_seed
    };
    let mut jobs = Vec::new();
    for benchmark in TASKS {
        for &distribution in &plan.mapping.distributions {
            for &seed in &plan.mapping.seeds {
                jobs.push((benchmark, distribution, seed));
            }
        }
    }
    parallel(&jobs, workers, |&(benchmark, distribution, seed)| {
        let group = match distribution {
            Distribution::Uniform => Group::UniformRandom,
            Distribution::Seeded => Group::SeededRandom,
            Distribution::ArchitectureAware => Group::ArchitectureAware,
            Distribution::Sparse => Group::SparseRandom,
            _ => return Err("Unexpected mapping distribution.".into()),
        };
        let name = format!("{}-{}-{seed}", slug(benchmark), slug(group));
        let mut run = Run::mapping(
            plan.discovery.suite(benchmark),
            group,
            name.clone(),
            count * CALLS,
            Limits::default(),
        )?;
        // Each declared seed selects a disjoint stream of up to 65,536 generator seeds.
        for index in 0..count {
            let sample = seed * 65_536 + index;
            run.add(
                generate(distribution, u64::from(sample)),
                Origin::Sample {
                    distribution,
                    seed: sample,
                },
            )?;
        }
        archive(&folder.join(format!("{name}.json")), &run)
    })?;
    if pilot {
        return Ok(());
    }
    let refs = references(source)?;
    for benchmark in TASKS {
        for group in [
            Group::Evolved,
            Group::FrozenCore,
            Group::OutputOnly,
            Group::TrainedReference,
        ] {
            let entries: Vec<_> = refs
                .entrants
                .iter()
                .filter(|model| {
                    model.task == benchmark
                        && model.group() == group
                        && (model.is_trained() || model.origin["group"] != "random")
                })
                .collect();
            let name = format!("{}-{}", slug(benchmark), slug(group));
            let mut run = Run::mapping(
                plan.discovery.suite(benchmark),
                group,
                name.clone(),
                entries.len() as u32 * CALLS,
                Limits::default(),
            )?;
            for model in entries {
                let origin = Origin::Imported {
                    source: if model.is_trained() { PHASE71 } else { PHASE72 }.into(),
                    name: model.name.clone(),
                };
                run.add(model.address(source)?, origin)?;
            }
            archive(&folder.join(format!("{name}.json")), &run)?;
        }
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct Entrant {
    benchmark: Benchmark,
    model_id: String,
    source: String,
    cohort: String,
    cell: Option<usize>,
    quality: Option<Quality>,
}

#[derive(Serialize, Deserialize)]
struct Selection {
    seed: u32,
    rounds: u32,
    comparisons: u32,
    simultaneous_half_width: f64,
    entrants: Vec<Entrant>,
}

fn freeze(plan: &Plan, root: &Path, source: &Path) -> Result<()> {
    let selected = root.join("selected");
    fs::create_dir(&selected)?;
    let folder = root.join("search/middle");
    let mut paths: Vec<_> = fs::read_dir(&folder)?.collect::<std::io::Result<Vec<_>>>()?;
    paths.sort_by_key(|entry| entry.file_name());
    let mut winners = BTreeMap::<(String, String, usize), (Entrant, BabelAddress)>::new();
    for entry in paths {
        let run = Run::import(&fs::read_to_string(entry.path())?)?;
        let atlas = run.atlas();
        let method = slug(atlas.group);
        let benchmark = slug(atlas.suite.benchmark);
        let source = format!("search/middle/{}", entry.file_name().to_string_lossy());
        for (&cell, slot) in &atlas.cells {
            let band = plan
                .independent
                .diversity_bin_bands
                .iter()
                .position(|[lo, hi]| (*lo..=*hi).contains(&(cell % 10)))
                .ok_or("Cell missed the selection bands.")?;
            let key = (benchmark.clone(), method.clone(), band);
            let model = atlas.model(&slot.elite_id).unwrap();
            let quality = Quality::from_profile(&model.profile);
            let replace = winners.get(&key).is_none_or(|(previous, _)| {
                quality.compare(previous.quality.unwrap()).is_gt()
                    || (quality == previous.quality.unwrap() && slot.elite_id < previous.model_id)
            });
            if replace {
                winners.insert(
                    key,
                    (
                        Entrant {
                            benchmark: atlas.suite.benchmark,
                            model_id: slot.elite_id.clone(),
                            source: source.clone(),
                            cohort: method.clone(),
                            cell: Some(cell),
                            quality: Some(quality),
                        },
                        model.address.clone(),
                    ),
                );
            }
        }
    }
    let mut entrants = Vec::new();
    let mut seen = BTreeSet::new();
    for (entrant, address) in winners.into_values() {
        let name = format!("{}-{}", slug(entrant.benchmark), entrant.model_id);
        if seen.insert(name.clone()) {
            fs::write(selected.join(format!("{name}.babel")), address.to_file())?;
            entrants.push(entrant);
        }
    }
    for model in references(source)?
        .entrants
        .into_iter()
        .filter(PreviousEntrant::is_trained)
    {
        let address = model.address(source)?;
        let name = format!("{}-{}", slug(model.task), model.model_id);
        fs::write(selected.join(format!("{name}.babel")), address.to_file())?;
        entrants.push(Entrant {
            benchmark: model.task,
            model_id: model.model_id,
            source: format!("mapping/{}-trained_reference.json", slug(model.task)),
            cohort: model.name,
            cell: None,
            quality: None,
        });
    }
    let comparisons = entrants.len() as u32 * BANK_COUNT;
    let rounds = plan.independent.rounds;
    let half_width =
        ((2.0 * f64::from(comparisons) / 0.05).ln() / (2.0 * f64::from(rounds))).sqrt();
    write(
        &selected.join("selection.json"),
        &Selection {
            seed: plan.independent.seed,
            rounds,
            comparisons,
            simultaneous_half_width: half_width,
            entrants,
        },
    )
}

fn assess(plan: &Plan, root: &Path, workers: usize) -> Result<()> {
    let selected = root.join("selected");
    let selection: Selection = read(&selected.join("selection.json"))?;
    if selection.seed != plan.independent.seed
        || selection.rounds != plan.independent.rounds
        || selection.comparisons != selection.entrants.len() as u32 * BANK_COUNT
    {
        return Err("Selection differs from the frozen independent test plan.".into());
    }
    let results = root.join("independent");
    fs::create_dir(&results)?;
    parallel(&selection.entrants, workers, |entrant| {
        let name = format!("{}-{}", slug(entrant.benchmark), entrant.model_id);
        let address = BabelAddress::from_file(&fs::read(selected.join(format!("{name}.babel")))?)?;
        if address.model_id() != entrant.model_id {
            return Err("Model ID changed after selection.".into());
        }
        let assessment = assess_behavior(
            &BabelMind::new(address),
            entrant.benchmark,
            selection.seed,
            selection.rounds,
            selection.comparisons,
        )?;
        write(&results.join(format!("{name}.json")), &assessment)
    })?;
    let mut sources = BTreeMap::<&str, Vec<&Entrant>>::new();
    for entrant in &selection.entrants {
        sources.entry(&entrant.source).or_default().push(entrant);
    }
    for (source, entrants) in sources {
        let path = root.join(source);
        let mut run = Run::import(&fs::read_to_string(&path)?)?;
        for entrant in entrants {
            if run.atlas().model(&entrant.model_id).is_some() {
                let name = format!("{}-{}.json", slug(entrant.benchmark), entrant.model_id);
                let assessment = read(&results.join(name))?;
                run.attach_independent(&entrant.model_id, Independent::from(&assessment))?;
            }
        }
        archive(&path, &run)?;
    }
    Ok(())
}

fn parity(plan: &Plan) -> Result<()> {
    for benchmark in TASKS {
        for &scope in &plan.search.scopes {
            for &method in &plan.search.methods {
                let config = Config {
                    method,
                    scope,
                    initialization_seed: "226".into(),
                    search_seed: plan.search.search_seed,
                    distribution: plan.search.distribution,
                    initial_population: 3,
                    mutation_count: 17,
                    mutation_strength: 8,
                };
                let suite = plan.discovery.suite(benchmark);
                let mut run = Run::search(suite, config.clone(), 12 * CALLS, Limits::default())?;
                while run.step()? {}
                let mut archive: Value = serde_json::from_str(&run.export()?)?;
                archive["atlas"]["work"]["duration_micros"] = json!(0);
                println!(
                    "{}",
                    json!({"suite": suite, "config": config, "expected": archive})
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let plan: Plan = serde_json::from_str(PLAN)?;
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [op] if op == "parity" => parity(&plan),
        [op, root, source, workers] if op == "pilot" => {
            let root = Path::new(root);
            let workers = workers.parse()?;
            search(&plan, root, true, workers)?;
            mapping(&plan, root, Path::new(source), true, workers)
        }
        [op, root, workers] if op == "search" => search(&plan, Path::new(root), false, workers.parse()?),
        [op, root, source, workers] if op == "mapping" => {
            mapping(&plan, Path::new(root), Path::new(source), false, workers.parse()?)
        }
        [op, root, source] if op == "freeze" => freeze(&plan, Path::new(root), Path::new(source)),
        [op, root, workers] if op == "assess" => assess(&plan, Path::new(root), workers.parse()?),
        _ => Err("Usage: behavioral_atlas_study pilot ROOT REFERENCES WORKERS | search ROOT WORKERS | mapping ROOT REFERENCES WORKERS | freeze ROOT REFERENCES | assess ROOT WORKERS | parity".into()),
    }
}
