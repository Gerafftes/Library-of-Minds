//! Experiment T. Damage a validated Q8 reference, then search from frozen damaged addresses.

use mind_engine::EMBEDDING_DIM;
use mind_engine::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use mind_engine::behavior::{cell_index, greedy_output_diversity, parent_index};
use mind_engine::benchmark::retrieval::{Bank, fitness, preflight};
use mind_engine::guided::{
    frozen_core::Benchmark,
    sensitivity::{self, Intervention},
};
use mind_engine::research_weights::{
    Distribution, MutationConfig, generate, landscape::Geometry, mutate_audited, mutate_subset,
    tensor_catalog,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::ops::RangeInclusive;
use std::path::Path;
use std::rc::Rc;
use std::{error::Error, fs};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const VERSION: &str = "phase-7.4-recovery-t-v1";
const REFERENCE_ID: &str = "cc18006de9f235626fb0d398284fb68d57bbe18cec005b3d598e631c4aa3e0d6";
const DOSES: [f64; 9] = [0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0];
const CHECKPOINTS: [usize; 8] = [1, 8, 10, 26, 52, 104, 160, 250];
const MAX_CANDIDATES: usize = 250;
const RECOVERY_VALIDATION_SEED: u64 = 74626;

fn emit(value: &impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn answer_mask(labels: RangeInclusive<u8>) -> Vec<usize> {
    let tensors = tensor_catalog();
    let weights = tensors
        .iter()
        .find(|t| t.name == "byte_head.weight")
        .unwrap();
    let biases = tensors.iter().find(|t| t.name == "byte_head.bias").unwrap();
    labels
        .clone()
        .flat_map(|label| {
            let start = weights.start + usize::from(label) * EMBEDDING_DIM;
            start..start + EMBEDDING_DIM
        })
        .chain(labels.map(|label| biases.start + usize::from(label)))
        .collect()
}

fn project(root: &BabelAddress, source: &BabelAddress, indices: &[usize]) -> BabelAddress {
    let mut bytes = root.as_bytes().to_vec();
    for &index in indices {
        bytes[index] = source.as_bytes()[index];
    }
    BabelAddress::from_bytes(&bytes).expect("a full projected Q8 address")
}

fn same_frozen(root: &BabelAddress, child: &BabelAddress, indices: &[usize]) -> bool {
    let mut first = 0;
    for &index in indices {
        if root.as_bytes()[first..index] != child.as_bytes()[first..index] {
            return false;
        }
        first = index + 1;
    }
    root.as_bytes()[first..] == child.as_bytes()[first..]
}

fn edit_count(percent: f64) -> usize {
    (percent * ADDRESS_BYTES as f64 / 100.0).round().max(1.0) as usize
}

fn signed_edit(
    parent: &BabelAddress,
    count: usize,
    seed: u64,
) -> Result<(
    BabelAddress,
    Vec<mind_engine::research_weights::Change>,
    mind_engine::research_weights::ProjectionAudit,
)> {
    let config = MutationConfig {
        rate: count as f64 / ADDRESS_BYTES as f64,
        max_changes: count,
        strength: 32,
        ..MutationConfig::default()
    };
    Ok(mutate_audited(parent, &config, seed)?)
}

#[derive(Serialize)]
struct Observation {
    raw_exact: f64,
    combined: f64,
    outputs: Vec<u8>,
}

impl Observation {
    fn new((scores, outputs): (fitness::FitnessScores, Vec<u8>)) -> Self {
        Self {
            raw_exact: scores.raw_exact,
            combined: scores.combined,
            outputs,
        }
    }
}

struct DamageStudy<'a> {
    bank: &'a Bank,
    geometry: Geometry<'a>,
    base: Observation,
}

impl DamageStudy<'_> {
    fn record(&self, child: BabelAddress, recipe: Value) -> Result<(String, f64)> {
        let id = child.model_id();
        let distance = self.geometry.distances(&child);
        let outcome = Observation::new(fitness::evaluate(self.bank, &BabelMind::new(child)));
        let flips = self
            .base
            .outputs
            .iter()
            .zip(&outcome.outputs)
            .filter(|(a, b)| a != b)
            .count();
        emit(&json!({
            "type":"damage", "recipe":recipe, "model_id":id, "distance":distance,
            "observation":outcome,"functional_distance":flips as f64 / outcome.outputs.len() as f64,
        }))?;
        Ok((id, outcome.raw_exact))
    }
}

fn damage(input: &Path, work: &Path) -> Result<()> {
    let root = BabelAddress::from_file(&fs::read(input)?)?;
    if root.model_id() != REFERENCE_ID {
        return Err("The reference differs from the frozen Experiment Q address.".into());
    }
    let benchmark = Benchmark::Character;
    let mind = BabelMind::new(root.clone());
    let validation = Bank::validation(benchmark, preflight::VALIDATION_SEED);
    let full = Observation::new(fitness::evaluate(&validation, &mind));
    if full.raw_exact != 1.0 {
        return Err(
            "The frozen reference failed to reproduce its full public validation score.".into(),
        );
    }
    let bank = Bank::validation_prefix(benchmark, preflight::VALIDATION_SEED, 64)?;
    let recovery_bank = Bank::validation_prefix(benchmark, RECOVERY_VALIDATION_SEED, 128)?;
    let recovery = Observation::new(fitness::evaluate(&recovery_bank, &mind));
    let study = DamageStudy {
        bank: &bank,
        geometry: Geometry::new(&root),
        base: Observation::new(fitness::evaluate(&bank, &mind)),
    };
    let candidates = work.join("candidates");
    fs::create_dir(&candidates)?;
    emit(&json!({
        "type":"reference","version":VERSION,"model_id":REFERENCE_ID,
        "full_public_validation":full,"damage_baseline":study.base,"recovery_baseline":recovery,
        "recovery_mask":answer_mask(b'A'..=b'D'),"retention_threshold":0.95,
    }))?;

    for replicate in 0..8 {
        let seed = 761000 + replicate;
        let (_, mut direction, _) = signed_edit(&root, ADDRESS_BYTES, seed)?;
        direction.sort_by_cached_key(|edit| {
            let mut digest = Sha256::new();
            digest.update(seed.to_le_bytes());
            digest.update((edit.index as u64).to_le_bytes());
            (<[u8; 32]>::from(digest.finalize()), edit.index)
        });
        let mut chain = root.as_bytes().to_vec();
        let mut previous_count = 0;
        let mut previous_id = REFERENCE_ID.to_owned();
        for (stage, percent) in DOSES.into_iter().enumerate() {
            let count = edit_count(percent);
            let independent_seed = 760000 + 100 * replicate + stage as u64;
            let (variant, edits, audit) = signed_edit(&root, count, independent_seed)?;
            assert_eq!(edits.len(), count);
            study.record(variant, json!({"mechanism":"independent", "percent":percent,"stage":stage,
                "count":count,"strength":32,"seed":independent_seed,"replicate":replicate,"audit":audit}))?;
            for change in &direction[previous_count..count] {
                assert_eq!(chain[change.index] as i8, change.before);
                chain[change.index] = change.after as u8;
            }
            let staged = BabelAddress::from_bytes(&chain)?;
            assert_eq!(study.geometry.distances(&staged).hamming, count);
            (previous_id, _) = study.record(
                staged,
                json!({"mechanism":"chain","percent":percent,
                "stage":stage,"count":count,"additional_count":count-previous_count,
                "strength":32,"seed":seed,"replicate":replicate,"previous_model_id":previous_id}),
            )?;
            previous_count = count;
        }
    }
    for (i, scope) in sensitivity::GROUPS[..7]
        .iter()
        .copied()
        .chain(["full_model"])
        .enumerate()
    {
        let count = if scope == "full_model" {
            ADDRESS_BYTES
        } else {
            let names = sensitivity::tensor_names(scope)?;
            tensor_catalog()
                .iter()
                .filter(|t| names.iter().any(|name| name == t.name))
                .map(|tensor| tensor.count)
                .sum()
        };
        for replicate in 0..8 {
            let seed = 762000 + 100 * i as u64 + replicate;
            let donor = generate(Distribution::LayerSpecific, seed);
            let variant = if scope == "full_model" {
                donor
            } else {
                sensitivity::apply(&root, scope, Intervention::Transplant, seed, Some(&donor))?.0
            };
            study.record(
                variant,
                json!({"mechanism":"reset","scope":scope,"percent":100.0,
                "count":count,"seed":seed,"replicate":replicate,"donor":"layer_specific"}),
            )?;
        }
    }
    for severity in ["moderate", "severe"] {
        let mut accepted = 0;
        for slot in 0..64 {
            let label = b'A' + (slot % 4) as u8;
            let (seed, labels) = if severity == "moderate" {
                (763000 + slot, label..=label)
            } else {
                (764000 + slot, b'A'..=b'D')
            };
            let donor = generate(Distribution::LayerSpecific, seed);
            let indices = answer_mask(labels.clone());
            let variant = project(&root, &donor, &indices);
            let name = format!("{severity}-{slot:02}");
            fs::write(candidates.join(format!("{name}.babel")), variant.to_file())?;
            let (_, exact) = study.record(
                variant,
                json!({"mechanism":"start_candidate",
                "severity":severity,"name":name,"slot":slot,"seed":seed,"count":indices.len(),
                "donor":"layer_specific","labels":labels.map(char::from).collect::<String>()}),
            )?;
            accepted += usize::from(if severity == "moderate" {
                (0.50..=0.90).contains(&exact)
            } else {
                exact <= 0.375
            });
            if slot >= 15 && accepted >= 4 {
                break;
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Start {
    name: String,
    severity: String,
    model_id: String,
    search_seed: u32,
}

#[derive(Deserialize)]
struct Starts {
    version: String,
    reference_id: String,
    mask_indices: Vec<usize>,
    starts: Vec<Start>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Method {
    RandomSearch,
    HillClimbing,
    StandardEvolution,
    MapElites,
}

impl Method {
    const ALL: [Self; 4] = [
        Self::RandomSearch,
        Self::HillClimbing,
        Self::StandardEvolution,
        Self::MapElites,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::RandomSearch => "random_search",
            Self::HillClimbing => "hill_climbing",
            Self::StandardEvolution => "standard_evolution",
            Self::MapElites => "map_elites",
        }
    }
}

struct Candidate {
    address: BabelAddress,
    id: String,
    combined: f64,
}

impl Candidate {
    fn compare(&self, other: &Self) -> Ordering {
        self.combined
            .total_cmp(&other.combined)
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Default)]
struct Search {
    best: Option<Rc<Candidate>>,
    population: Vec<Rc<Candidate>>,
    atlas: BTreeMap<usize, Rc<Candidate>>,
}

struct Optimized {
    trace: Vec<Value>,
    milestones: Vec<(usize, Rc<Candidate>)>,
}

impl Search {
    fn retain(&mut self, candidate: Rc<Candidate>, cell: usize, method: Method) {
        if self
            .best
            .as_ref()
            .is_none_or(|best| candidate.compare(best).is_gt())
        {
            self.best = Some(candidate.clone());
        }
        if self
            .atlas
            .get(&cell)
            .is_none_or(|elite| candidate.compare(elite).is_gt())
        {
            self.atlas.insert(cell, candidate.clone());
        }
        if method == Method::StandardEvolution
            && !self.population.iter().any(|p| p.id == candidate.id)
        {
            let position = self
                .population
                .partition_point(|p| p.compare(&candidate).is_gt());
            self.population.insert(position, candidate);
            self.population.truncate(8);
        }
    }

    fn parent(&self, method: Method, search_seed: u32, sequence: u32) -> &Rc<Candidate> {
        let pick = |n| parent_index(search_seed, sequence, n);
        match method {
            Method::HillClimbing => self.best.as_ref().expect("evaluated start"),
            Method::StandardEvolution => &self.population[pick(self.population.len())],
            Method::MapElites => self
                .atlas
                .values()
                .nth(pick(self.atlas.len()))
                .expect("occupied cell"),
            Method::RandomSearch => unreachable!("random search uses no mutation parent"),
        }
    }
}

fn optimize(
    damaged: &BabelAddress,
    start: &Start,
    method: Method,
    mask: &[usize],
    discovery: &fitness::OutputOnlyEvaluator,
) -> Result<Optimized> {
    let mut search = Search::default();
    let mut trace = Vec::with_capacity(MAX_CANDIDATES);
    let mut milestones = Vec::new();
    for sequence in 0..MAX_CANDIDATES as u32 {
        let seed = start
            .search_seed
            .wrapping_add(sequence.wrapping_mul(0x9e37_79b9));
        let (address, origin) = if sequence == 0 {
            (damaged.clone(), json!({"kind":"damaged"}))
        } else if sequence < 8 || method == Method::RandomSearch {
            let donor = generate(Distribution::ArchitectureAware, u64::from(seed));
            (
                project(damaged, &donor, mask),
                json!({"kind":"sample","seed":seed}),
            )
        } else {
            let parent = search.parent(method, start.search_seed, sequence);
            let (address, changes) = mutate_subset(&parent.address, mask, 17, 8, u64::from(seed))?;
            (
                address,
                json!({"kind":"mutation","seed":seed,"parent_id":parent.id,"changes":changes}),
            )
        };
        if !same_frozen(damaged, &address, mask) {
            return Err(
                "Recovery changed a coordinate outside the damaged model's search mask.".into(),
            );
        }
        let mind = BabelMind::new(address.clone());
        let (scores, outputs) = discovery.evaluate(&mind)?;
        let cell = cell_index(
            greedy_output_diversity(&outputs),
            scores.correct_reaction_rate,
        )?;
        let candidate = Rc::new(Candidate {
            address,
            id: mind.model_id().to_owned(),
            combined: scores.combined,
        });
        search.retain(candidate.clone(), cell, method);
        let ordinal = (sequence + 1) as usize;
        let best = search.best.as_ref().unwrap();
        trace.push(
            json!({"ordinal":ordinal,"model_id":candidate.id,"combined":candidate.combined,
            "raw_exact":scores.raw_exact,"cell":cell,"occupied_cells":search.atlas.len(),
            "incumbent_id":best.id,"origin":origin}),
        );
        if CHECKPOINTS.contains(&ordinal) {
            milestones.push((ordinal, best.clone()));
        }
    }
    Ok(Optimized { trace, milestones })
}

fn recover(work: &Path) -> Result<()> {
    let manifest = fs::read(work.join("starts.json"))?;
    let Starts {
        version,
        reference_id,
        mask_indices,
        starts,
    } = serde_json::from_slice(&manifest)?;
    if version != VERSION
        || reference_id != REFERENCE_ID
        || mask_indices != answer_mask(b'A'..=b'D')
        || starts.len() != 8
    {
        return Err(
            "Use the frozen Experiment T starts and the 260-coordinate answer mask.".into(),
        );
    }
    let mut ids = BTreeSet::new();
    let damaged: Vec<_> = starts
        .iter()
        .enumerate()
        .map(|(index, start)| -> Result<_> {
            let severity = if index < 4 { "moderate" } else { "severe" };
            if start.severity != severity
                || start.search_seed != 765000 + index as u32
                || !start.name.starts_with(severity)
                || !start
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                return Err("Invalid recovery start metadata.".into());
            }
            let address = BabelAddress::from_file(&fs::read(
                work.join("starts").join(format!("{}.babel", start.name)),
            )?)?;
            if address.model_id() != start.model_id
                || start.model_id == REFERENCE_ID
                || !ids.insert(&start.model_id)
            {
                return Err("Recovery start identity mismatch.".into());
            }
            Ok(address)
        })
        .collect::<Result<_>>()?;
    if damaged
        .iter()
        .any(|child| !same_frozen(&damaged[0], child, &mask_indices))
    {
        return Err("Recovery starts must share all coordinates outside the answer mask.".into());
    }
    let discovery = Bank::discovery(Benchmark::Character, preflight::DISCOVERY_SEED);
    let validation = Bank::validation_prefix(Benchmark::Character, RECOVERY_VALIDATION_SEED, 128)?;
    let discovery_rows = discovery.rows().count();
    let validation_rows = validation.rows().count();
    let mind = BabelMind::new(damaged[0].clone());
    let discovery = fitness::OutputOnlyEvaluator::new(&discovery, &mind);
    let validation = fitness::OutputOnlyEvaluator::new(&validation, &mind);
    let endpoints = work.join("endpoints");
    fs::create_dir(&endpoints)?;
    emit(
        &json!({"type":"header","version":VERSION,"provenance":"trained_reference_recovery",
        "reference_id":REFERENCE_ID,"starts_sha256":format!("{:x}",Sha256::digest(&manifest)),
        "fitness_version":fitness::VERSION,"discovery_rows":discovery_rows,"validation_rows":validation_rows,
        "validation_seed":RECOVERY_VALIDATION_SEED,"trunk_evaluations":discovery_rows+validation_rows,
        "checkpoints":CHECKPOINTS,"methods":Method::ALL}),
    )?;

    for (start, damaged) in starts.iter().zip(&damaged) {
        for method in Method::ALL {
            let Optimized { trace, milestones } =
                optimize(damaged, start, method, &mask_indices, &discovery)?;
            let (end, best) = milestones.last().expect("a budget endpoint");
            assert_eq!(*end, MAX_CANDIDATES);
            let file = format!("{}-{}.babel", start.name, method.name());
            fs::write(endpoints.join(&file), best.address.to_file())?;
            let readouts: Vec<_> = milestones
                .iter()
                .map(|(ordinal, best)| -> Result<Value> {
                    let observed = Observation::new(
                        validation.evaluate(&BabelMind::new(best.address.clone()))?,
                    );
                    Ok(
                        json!({"candidates":ordinal,"optimization_logits":ordinal*discovery_rows,
                    "model_id":best.id,"discovery_combined":best.combined,"validation":observed}),
                    )
                })
                .collect::<Result<_>>()?;
            emit(
                &json!({"type":"run","provenance":"trained_reference_recovery",
                "start":start.name,"severity":start.severity,"start_id":start.model_id,"method":method,
                "search_seed":start.search_seed,"trace":trace,"curve":readouts,
                "endpoint_id":best.id,"endpoint_file":file,
                "optimization_logits":MAX_CANDIDATES*discovery_rows,
                "validation_logits":CHECKPOINTS.len()*validation_rows}),
            )?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [cmd, reference, work] if cmd == "damage" => damage(Path::new(reference), Path::new(work)),
        [cmd, work] if cmd == "recover" => recover(Path::new(work)),
        _ => Err("Use damage REFERENCE WORK_DIRECTORY or recover WORK_DIRECTORY.".into()),
    }
}
