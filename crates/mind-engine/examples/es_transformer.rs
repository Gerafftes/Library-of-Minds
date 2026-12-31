//! Experiments U/V: paired native transformer runs across the three ES precision modes.

#[path = "es_transformer/baselines.rs"]
mod baselines;

use mind_engine::PARAMETER_COUNT;
use mind_engine::babel::BabelAddress;
use mind_engine::benchmark::retrieval::{Bank, fitness, preflight};
use mind_engine::evolution::es::transformer::{
    Evaluator, Projector, TENSORS, TensorQuantization, decoded_center,
};
use mind_engine::evolution::es::{Config, Engine, Variant};
use mind_engine::guided::{
    frozen_core::Benchmark,
    parameter_mask::{Mask, Scope},
};
use mind_engine::research_weights::{Distribution, generate, tensor_catalog};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::{error::Error, fs};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const VERSION: &str = "phase-7.4-es-transformer-v1";
const SEEDS: [u64; 3] = [226, 7, 73];

#[derive(Clone, Copy, Serialize)]
struct Recipe {
    population: usize,
    sigma: f32,
    alpha: f32,
}

const RECIPES: [Recipe; 9] = [
    Recipe {
        population: 16,
        sigma: 0.015625,
        alpha: 0.0625,
    },
    Recipe {
        population: 32,
        sigma: 0.015625,
        alpha: 0.0625,
    },
    Recipe {
        population: 64,
        sigma: 0.015625,
        alpha: 0.0625,
    },
    Recipe {
        population: 128,
        sigma: 0.015625,
        alpha: 0.0625,
    },
    Recipe {
        population: 32,
        sigma: 0.00390625,
        alpha: 0.0625,
    },
    Recipe {
        population: 32,
        sigma: 0.046875,
        alpha: 0.0625,
    },
    Recipe {
        population: 32,
        sigma: 0.015625,
        alpha: 0.015625,
    },
    Recipe {
        population: 32,
        sigma: 0.015625,
        alpha: 0.25,
    },
    Recipe {
        population: 32,
        sigma: 0.0009765625,
        alpha: 0.0009765625,
    },
];

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Stage {
    Head,
    Recovery,
    Untrained,
}

impl Stage {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "head" => Self::Head,
            "recovery" => Self::Recovery,
            "untrained" => Self::Untrained,
            _ => return Err("Choose head, recovery or untrained.".into()),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Head => "head",
            Self::Recovery => "recovery",
            Self::Untrained => "untrained",
        }
    }

    fn evaluation_bank(self, pilot: bool) -> Result<Bank> {
        let seed = match (self, pilot) {
            (Self::Head, true) => 74810,
            (Self::Recovery, true) => 74820,
            (Self::Untrained, true) => 74830,
            (Self::Head, false) => 74840,
            (Self::Recovery, false) => 74626,
            (Self::Untrained, false) => 74850,
        };
        Ok(Bank::validation_prefix(
            Benchmark::Character,
            seed,
            if pilot { 32 } else { 128 },
        )?)
    }

    fn cap(self, pilot: bool) -> usize {
        if pilot {
            136
        } else if self == Self::Head {
            1041
        } else {
            250
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Fp32,
    LatentQ8,
    ProjectedQ8,
}

impl Mode {
    const ALL: [Self; 3] = [Self::Fp32, Self::LatentQ8, Self::ProjectedQ8];
    fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::LatentQ8 => "latent_q8",
            Self::ProjectedQ8 => "projected_q8",
        }
    }
}

#[derive(Deserialize)]
struct RecoveryStart {
    name: String,
    severity: String,
    model_id: String,
    search_seed: u32,
}

#[derive(Deserialize)]
struct RecoveryStarts {
    mask_indices: Vec<usize>,
    starts: Vec<RecoveryStart>,
}

struct Root {
    name: String,
    group: String,
    address: BabelAddress,
    editable: Box<[Range<usize>]>,
    seed: u64,
}

fn emit(value: &Value) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn read_address(path: &Path) -> Result<BabelAddress> {
    Ok(BabelAddress::from_file(&fs::read(path)?)?)
}

fn grouped_indices(indices: &[usize]) -> Result<Box<[Range<usize>]>> {
    if indices.is_empty()
        || indices.windows(2).any(|p| p[0] >= p[1])
        || indices
            .last()
            .is_some_and(|&index| index >= PARAMETER_COUNT)
    {
        return Err("Recovery mask is not sorted and canonical.".into());
    }
    let mut spans: Vec<Range<usize>> = Vec::new();
    for &index in indices {
        if let Some(last) = spans.last_mut().filter(|last| last.end == index) {
            last.end += 1;
        } else {
            spans.push(index..index + 1);
        }
    }
    Ok(spans.into_boxed_slice())
}

fn roots(work: &Path, stage: Stage, pilot: bool) -> Result<Vec<Root>> {
    let head: Box<[_]> = Mask::new(Scope::OutputOnly).mutable_ranges().into();
    match (stage, pilot) {
        (Stage::Head, _) => {
            let seeds = if pilot { &SEEDS[..1] } else { &SEEDS[..] };
            seeds
                .iter()
                .map(|&seed| {
                    let source = read_address(&work.join(format!("head-{seed}.babel")))?;
                    let mut bytes = source.as_bytes().to_vec();
                    for range in &head {
                        bytes[range.clone()].fill(0);
                    }
                    Ok(Root {
                        name: format!("head-{seed}"),
                        group: "trained_trunk_zero_head".into(),
                        address: BabelAddress::from_bytes(&bytes)?,
                        editable: head.clone(),
                        seed: if pilot { 770500 } else { 770600 + seed },
                    })
                })
                .collect()
        }
        (Stage::Recovery, _) => {
            let manifest: RecoveryStarts =
                serde_json::from_slice(&fs::read(work.join("starts.json"))?)?;
            let editable = grouped_indices(&manifest.mask_indices)?;
            if manifest.starts.len() != 8 || manifest.mask_indices.len() != 260 {
                return Err(
                    "Use the eight Experiment T starts with their 260-coordinate mask.".into(),
                );
            }
            if pilot {
                let root = read_address(&work.join("head-226.babel"))?;
                ["moderate", "severe"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, label)| {
                        let donor = generate(Distribution::LayerSpecific, 771001 + i as u64);
                        let mut bytes = root.as_bytes().to_vec();
                        let head_tensor = tensor_catalog()
                            .iter()
                            .find(|t| t.name == "byte_head.weight")
                            .unwrap();
                        let bias = tensor_catalog()
                            .iter()
                            .find(|t| t.name == "byte_head.bias")
                            .unwrap();
                        let first = head_tensor.start + usize::from(b'A') * 64;
                        if i == 0 {
                            bytes[first..first + 64]
                                .copy_from_slice(&donor.as_bytes()[first..first + 64]);
                            let index = bias.start + usize::from(b'A');
                            bytes[index] = donor.as_bytes()[index];
                        } else {
                            for range in &editable {
                                bytes[range.clone()]
                                    .copy_from_slice(&donor.as_bytes()[range.clone()]);
                            }
                        }
                        Ok(Root {
                            name: format!("pilot-{label}"),
                            group: label.into(),
                            address: BabelAddress::from_bytes(&bytes)?,
                            editable: editable.clone(),
                            seed: 771500 + i as u64,
                        })
                    })
                    .collect()
            } else {
                manifest
                    .starts
                    .into_iter()
                    .map(|s| {
                        if !s
                            .name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                        {
                            return Err("Invalid recovery start name.".into());
                        }
                        let address =
                            read_address(&work.join("starts").join(format!("{}.babel", s.name)))?;
                        if address.model_id() != s.model_id {
                            return Err("Recovery start identity mismatch.".into());
                        }
                        Ok(Root {
                            name: s.name,
                            group: s.severity,
                            address,
                            editable: editable.clone(),
                            seed: u64::from(s.search_seed),
                        })
                    })
                    .collect()
            }
        }
        (Stage::Untrained, _) => {
            let seeds = if pilot { &[7333][..] } else { &SEEDS[..] };
            Ok(seeds
                .iter()
                .map(|&seed| Root {
                    name: format!("untrained-{seed}"),
                    group: "untrained".into(),
                    address: generate(Distribution::ArchitectureAware, seed),
                    editable: std::iter::once(0..PARAMETER_COUNT).collect(),
                    seed: if pilot { 772500 } else { 772600 + seed },
                })
                .collect())
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct Score {
    combined: f64,
    raw_exact: f64,
}

impl From<fitness::FitnessScores> for Score {
    fn from(s: fitness::FitnessScores) -> Self {
        Self {
            combined: s.combined,
            raw_exact: s.raw_exact,
        }
    }
}

fn better(score: &Score, id: &str, best: &Score, best_id: &str) -> bool {
    score
        .combined
        .total_cmp(&best.combined)
        .then(best_id.cmp(id))
        .is_gt()
}

struct Selected {
    score: Score,
    id: String,
    vector: Box<[f32]>,
    address: BabelAddress,
}

struct Discovery<'a> {
    infer: Evaluator<'a>,
    projector: Projector,
    center: Box<[f32]>,
    center_address: BabelAddress,
    mode: Mode,
    best: Option<Arc<Selected>>,
    ids: Vec<String>,
    sums: [TensorQuantization; TENSORS],
    same_as_center: usize,
}

impl Discovery<'_> {
    fn score(&mut self, values: &[f32], in_population: bool) -> Result<Score> {
        let audit = self
            .projector
            .project(values, &self.center, &self.center_address)?;
        let address = self.projector.address();
        let id = address.model_id();
        let scored = if self.mode == Mode::Fp32 {
            values
        } else {
            self.projector.decoded()
        };
        let score = Score::from(self.infer.score(scored)?);
        if self
            .best
            .as_ref()
            .is_none_or(|b| better(&score, &id, &b.score, &b.id))
        {
            self.best = Some(Arc::new(Selected {
                score: score.clone(),
                id: id.clone(),
                vector: values.into(),
                address: address.clone(),
            }));
        }
        if in_population {
            self.same_as_center += usize::from(address == &self.center_address);
            self.ids.push(id);
            for (dst, src) in self.sums.iter_mut().zip(audit) {
                dst.add(src);
            }
        }
        Ok(score)
    }

    fn new_center(&mut self, values: &[f32]) {
        self.center.copy_from_slice(values);
        self.center_address = self.projector.address().clone();
    }
}

fn q8_validation(bank: &mut Evaluator<'_>, root: &Root, best: &Selected) -> Result<Value> {
    let fp32 = bank.score(&best.vector)?;
    let q8 = bank.score(&decoded_center(&best.address))?;
    // Both readouts are held outside selection. Re-encoding checks the archived candidate address.
    let mut probe = Projector::new(&root.address, &root.editable)?;
    probe.project(&best.vector, &best.vector, &best.address)?;
    assert_eq!(probe.address(), &best.address);
    Ok(json!({"fp32":Score::from(fp32),"q8":Score::from(q8)}))
}

fn save_fp32(path: &Path, vector: &[f32]) -> Result<()> {
    let bytes: Vec<_> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(path, bytes)?;
    Ok(())
}

fn es_run(
    root: &Root,
    stage: Stage,
    pilot: bool,
    mode: Mode,
    recipe_index: usize,
    work: &Path,
    banks: (&Bank, &Bank),
) -> Result<Value> {
    let (discovery, validation) = banks;
    let recipe = RECIPES[recipe_index];
    let frozen = stage != Stage::Untrained;
    let initial = decoded_center(&root.address);
    let variant = if frozen {
        Variant::Masked {
            dimension: PARAMETER_COUNT,
            editable: root.editable.clone(),
        }
    } else {
        Variant::Basic
    };
    let config = Config {
        variant,
        seed: root.seed,
        population: recipe.population,
        sigma: recipe.sigma,
        learning_rate: recipe.alpha,
        workers: 1,
        memory_budget_bytes: 2 * 1024 * 1024,
    };
    let mut engine = Engine::new(config.clone(), initial.clone())?;
    let mut state = Discovery {
        infer: Evaluator::new(discovery, &root.address, frozen),
        projector: Projector::new(&root.address, &root.editable)?,
        center: initial,
        center_address: root.address.clone(),
        mode,
        best: None,
        ids: vec![],
        sums: [TensorQuantization::default(); TENSORS],
        same_as_center: 0,
    };
    let tensor_steps = state.projector.tensor_steps();
    let mut seen = BTreeSet::new();
    let mut curve = Vec::new();
    let mut steps = Vec::new();
    let cap = stage.cap(pilot);
    let mut count = 1;
    let total_iterations = (cap - 1) / (recipe.population + 1);
    let mut center_score = state.score(engine.center(), false)?;
    if !pilot {
        curve.push((count, state.best.as_ref().unwrap().clone()));
    }
    for iteration in 1..=total_iterations {
        state.ids.clear();
        state.sums.fill(TensorQuantization::default());
        state.same_as_center = 0;
        let center_before_id = state.center_address.model_id();
        let mut proposed = None;
        let report = {
            let guard = Mutex::new(&mut state);
            engine.step_with_projection(
                |w| {
                    guard
                        .lock()
                        .unwrap()
                        .score(w, true)
                        .map_or(f64::NAN, |s| s.combined)
                },
                |before, draft| {
                    let mut s = guard.lock().unwrap();
                    let center = s.center_address.clone();
                    proposed = Some(s.projector.project(draft, before, &center)?);
                    if mode == Mode::ProjectedQ8 {
                        draft.copy_from_slice(s.projector.decoded());
                    }
                    Ok(())
                },
            )
        }?;
        let unique: BTreeSet<_> = state.ids.iter().collect();
        let unique_in_population = unique.len();
        let new_addresses = state
            .ids
            .iter()
            .filter(|&id| seen.insert(id.clone()))
            .count();
        count += recipe.population + 1;
        center_score = state.score(engine.center(), false)?;
        let anchor = state.center_address.clone();
        let installed = state
            .projector
            .project(engine.center(), &state.center, &anchor)?;
        if mode == Mode::ProjectedQ8 {
            assert!(installed.iter().all(|v| v.quantization_square == 0.0));
        }
        state.new_center(engine.center());
        let best = state.best.as_ref().unwrap();
        steps.push(json!({
            "iteration":iteration,"evaluations":count,"report":report,"center_before_id":center_before_id,
            "center_q8_id":state.center_address.model_id(),"center_score":center_score,"best_id":best.id,
            "candidate_ids":state.ids,"unchanged_candidates":state.same_as_center,
            "repeated_in_population":recipe.population-unique_in_population,
            "repeated_across_run":recipe.population-new_addresses,
            "candidate_tensors":state.sums,"proposed_update":proposed,"installed_update":installed,
        }));
        if iteration == total_iterations || (!pilot && [1, 2, 4, 8, 16, 32].contains(&iteration)) {
            curve.push((count, best.clone()));
        }
    }
    let mut validation_infer = Evaluator::new(validation, &root.address, frozen);
    let readouts: Vec<_> = curve
        .iter()
        .map(|(n, best)| -> Result<Value> {
            Ok(
                json!({"evaluations":n, "logits":n*discovery.rows().count(),"q8_id":best.id,
            "discovery":best.score,"validation":q8_validation(&mut validation_infer,root,best)?}),
            )
        })
        .collect::<Result<_>>()?;
    let best = state.best.unwrap();
    if !pilot {
        let output = work.join("models");
        let name = format!("{}-{}-{}", stage.name(), root.name, mode.name());
        fs::write(output.join(format!("{name}.babel")), best.address.to_file())?;
        save_fp32(&output.join(format!("{name}-best.f32le")), &best.vector)?;
        save_fp32(
            &output.join(format!("{name}-center.f32le")),
            engine.center(),
        )?;
        fs::write(
            output.join(format!("{name}-center.babel")),
            state.center_address.to_file(),
        )?;
    }
    let final_center = Selected {
        score: center_score,
        id: state.center_address.model_id(),
        vector: engine.center().into(),
        address: state.center_address,
    };
    let final_center_validation = q8_validation(&mut validation_infer, root, &final_center)?;
    let val_evals = 2 * (curve.len() + 1);
    let opt_logits = count * discovery.rows().count();
    let val_logits = val_evals * validation.rows().count();
    Ok(json!({
        "type":"es","version":VERSION,"stage":stage,"pilot":pilot,"mode":mode,
        "root":root.name,"group":root.group,"root_id":root.address.model_id(),"recipe_index":recipe_index,
        "recipe":recipe,"config":config,"evaluation_cap":cap,"evaluations":count,
        "optimization_logits":opt_logits,"validation_logits":val_logits,
        "transformer_calls":if frozen {discovery.rows().count()+validation.rows().count()} else {opt_logits+val_logits},
        "workspace_bytes":engine.memory_bytes(),"tensor_steps":tensor_steps,
        "steps":steps,"curve":readouts,"final_center_validation":final_center_validation,
        "final_center_q8_id":final_center.id,"incumbent_q8_id":best.id,
    }))
}

#[derive(Deserialize)]
struct Selection {
    stage: Stage,
    recipe_index: usize,
}

fn run(work: &Path, stage: Stage, pilot: bool, workers: usize) -> Result<()> {
    if !(1..=8).contains(&workers) {
        return Err("Choose one to eight trial workers.".into());
    }
    let discovery = Bank::discovery(Benchmark::Character, preflight::DISCOVERY_SEED);
    let validation = stage.evaluation_bank(pilot)?;
    let roots = roots(work, stage, pilot)?;
    let recipes: Vec<_> = if pilot {
        (0..RECIPES.len()).collect()
    } else {
        fs::create_dir_all(work.join("models"))?;
        let input: Selection = serde_json::from_slice(&fs::read(
            work.join(format!("selected-{}.json", stage.name())),
        )?)?;
        if input.stage != stage || input.recipe_index >= RECIPES.len() {
            return Err("Selection belongs to another stage or an unknown recipe.".into());
        }
        vec![input.recipe_index]
    };
    let mut jobs = Vec::new();
    for root in &roots {
        for &i in &recipes {
            for mode in Mode::ALL {
                jobs.push((root, mode, i));
            }
        }
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(&(root, mode, i)) =
                        jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        emit(&es_run(
                            root,
                            stage,
                            pilot,
                            mode,
                            i,
                            work,
                            (&discovery, &validation),
                        )?)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "Transformer trial worker panicked.")??;
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [phase, stage, work, workers] if phase == "pilot" || phase == "main" => run(
            Path::new(work),
            Stage::parse(stage)?,
            phase == "pilot",
            workers.parse()?,
        ),
        [phase, work, workers] if phase == "baseline" => baselines::untrained(Path::new(work), workers.parse()?),
        [phase, work] if phase == "match-recovery" => baselines::recovery(Path::new(work)),
        _ => Err("Use pilot or main STAGE WORK_DIRECTORY WORKERS, baseline WORK_DIRECTORY WORKERS, or match-recovery WORK_DIRECTORY.".into()),
    }
}
