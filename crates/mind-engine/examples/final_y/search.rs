use super::{Result, VERSION, name, parallel, save_json, sha};
use mind_engine::PARAMETER_COUNT;
use mind_engine::babel::{BabelAddress, encode_weights};
use mind_engine::behavior::final_eval::{
    BankEvaluator, DISCOVERY_CALLS, Discovery, DiscoveryBanks, Legacy, Score, VALIDATION_CALLS,
    Work, public_bank,
};
use mind_engine::behavior::parent_index;
use mind_engine::evolution::es::transformer::{Projector, decoded_center};
use mind_engine::evolution::es::{Config, Engine, Variant};
use mind_engine::generate_weights;
use mind_engine::guided::frozen_core::Benchmark;
use mind_engine::guided::parameter_mask::{Mask, Scope};
use mind_engine::research_weights::{Distribution, MutationConfig, generate, mutate};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const SEEDS: [u32; 6] = [226, 7, 73, 733, 7333, 73333];
const TASKS: [Benchmark; 2] = [Benchmark::Character, Benchmark::Retrieval];
const SCOPES: [Scope; 3] = [Scope::FullModel, Scope::FrozenCore, Scope::OutputOnly];
const POP: usize = 32;
const PILOT: usize = 67;
const MAIN: usize = 661;
const EXTENDED: usize = 1618;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Random,
    Standard,
    Multi,
    Map,
    Improved,
    Fp32,
    Latent,
    Projected,
}

const ARMS: [Arm; 8] = [
    Arm::Random,
    Arm::Standard,
    Arm::Multi,
    Arm::Map,
    Arm::Improved,
    Arm::Fp32,
    Arm::Latent,
    Arm::Projected,
];
impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Standard => "standard",
            Self::Multi => "multi",
            Self::Map => "map",
            Self::Improved => "map_i50",
            Self::Fp32 => "fp32",
            Self::Latent => "latent_q8",
            Self::Projected => "projected_q8",
        }
    }

    fn es(self) -> bool {
        matches!(self, Self::Fp32 | Self::Latent | Self::Projected)
    }
}

#[derive(Clone, Copy)]
struct Stratum {
    task: Benchmark,
    scope: Scope,
    seed: u32,
}

impl Stratum {
    fn scope(self) -> &'static str {
        match self.scope {
            Scope::FullModel => "full_model",
            Scope::FrozenCore => "frozen_core",
            Scope::OutputOnly => "output_only",
        }
    }

    fn key(self) -> u32 {
        91_000 + 16 * self.seed + u32::from(self.task == Benchmark::Retrieval)
    }

    fn path(self) -> String {
        format!("{}-{}-{}", name(self.task), self.scope(), self.seed)
    }
}

fn strata(pilot: bool) -> Vec<Stratum> {
    let seeds = if pilot { &SEEDS[..1] } else { &SEEDS[..] };
    seeds
        .iter()
        .flat_map(|&seed| {
            SCOPES
                .into_iter()
                .flat_map(move |scope| TASKS.map(|task| Stratum { task, scope, seed }))
        })
        .collect()
}

struct Member {
    address: BabelAddress,
    id: String,
    score: Score,
}

fn legacy_rank(a: &Member, b: &Member) -> Ordering {
    a.score
        .legacy
        .quality
        .compare(b.score.legacy.quality)
        .then(b.id.cmp(&a.id))
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize)]
struct Reuse {
    q8_profiles: usize,
    q8_legacy_profiles: usize,
    avoided_head_readouts: usize,
    avoided_transformer_paths: usize,
    avoided_transformer_tokens: usize,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Timing {
    proposal_seconds: f64,
    scoring_seconds: f64,
    parameter_update_seconds: f64,
}

struct Shared<'a> {
    scorer: Discovery<'a>,
    q8: HashMap<String, Score>,
    legacy: HashMap<String, Legacy>,
    fresh: Work,
}

#[derive(Serialize)]
struct Event {
    id: String,
    vector_sha256: Option<String>,
    origin: &'static str,
    seed: Option<u64>,
    parent: Option<String>,
    cell: usize,
    combined: f64,
    primary: f64,
    hit_q8: bool,
    hit_legacy: bool,
}

struct ArmRun<'a, 'bank> {
    shared: &'a mut Shared<'bank>,
    method: Arm,
    output: &'a Path,
    bytes: usize,
    setup: Work,
    trace: Vec<Event>,
    occupied: BTreeMap<usize, (mind_engine::behavior::Quality, String)>,
    seen: HashSet<String>,
    vectors: HashSet<String>,
    winner: Option<Member>,
    winner_f32: Option<Box<[f32]>>,
    actual: Work,
    reuse: Reuse,
    timing: Timing,
    started: Instant,
    workspace: usize,
}

fn vector_hash(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    let mut scratch = [0u8; 4096];
    for block in values.chunks(1024) {
        for (x, bytes) in block.iter().zip(scratch.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&x.to_le_bytes());
        }
        hash.update(&scratch[..4 * block.len()]);
    }
    format!("{:x}", hash.finalize())
}

impl<'a, 'bank> ArmRun<'a, 'bank> {
    fn new(
        shared: &'a mut Shared<'bank>,
        method: Arm,
        output: &'a Path,
        bytes: usize,
        setup: Work,
    ) -> Self {
        Self {
            shared,
            method,
            output,
            bytes,
            setup,
            trace: Vec::new(),
            occupied: BTreeMap::new(),
            seen: HashSet::new(),
            vectors: HashSet::new(),
            winner: None,
            winner_f32: None,
            actual: Work::default(),
            reuse: Reuse::default(),
            timing: Timing::default(),
            started: Instant::now(),
            workspace: 0,
        }
    }

    fn measure(
        &mut self,
        address: BabelAddress,
        vector: Option<&[f32]>,
        origin: &'static str,
        seed: Option<u64>,
        parent: Option<String>,
    ) -> Result<Member> {
        let started = Instant::now();
        let id = address.model_id();
        let native_id = vector.map(vector_hash);
        self.timing.proposal_seconds += started.elapsed().as_secs_f64();
        let scoring = Instant::now();
        let cache = vector
            .is_none()
            .then(|| self.shared.q8.get(&id).copied())
            .flatten();
        let known_legacy = self.shared.legacy.get(&id).copied();
        let before = self.actual;
        let score = if let Some(score) = cache {
            self.reuse.q8_profiles += 1;
            score
        } else {
            let (score, work) = self.shared.scorer.score(&address, vector, known_legacy)?;
            self.actual += work;
            self.shared.legacy.insert(id.clone(), score.legacy);
            if vector.is_none() {
                self.shared.q8.insert(id.clone(), score);
            }
            if known_legacy.is_some() {
                self.reuse.q8_legacy_profiles += 1;
            }
            score
        };
        self.reuse.avoided_head_readouts +=
            DISCOVERY_CALLS - (self.actual.head_readouts - before.head_readouts);
        self.reuse.avoided_transformer_paths += self.shared.fresh.transformer_paths
            - (self.actual.transformer_paths - before.transformer_paths);
        self.reuse.avoided_transformer_tokens += self.shared.fresh.transformer_token_steps
            - (self.actual.transformer_token_steps - before.transformer_token_steps);
        self.timing.scoring_seconds += scoring.elapsed().as_secs_f64();
        let member = Member { address, id, score };
        let quality = score.legacy.quality;
        if self
            .occupied
            .get(&score.legacy.cell)
            .is_none_or(|(q, id)| quality.compare(*q).then(id.cmp(&member.id)).is_gt())
        {
            self.occupied
                .insert(score.legacy.cell, (quality, member.id.clone()));
        }
        if self.winner.as_ref().is_none_or(|best| {
            score
                .combined
                .total_cmp(&best.score.combined)
                .then(best.id.cmp(&member.id))
                .is_gt()
        }) {
            self.winner = Some(Member {
                address: member.address.clone(),
                id: member.id.clone(),
                score,
            });
            self.winner_f32 = vector.map(Into::into);
        }
        self.seen.insert(member.id.clone());
        if let Some(s) = &native_id {
            self.vectors.insert(s.clone());
        }
        self.trace.push(Event {
            id: member.id.clone(),
            vector_sha256: native_id,
            origin,
            seed,
            parent,
            cell: score.legacy.cell,
            combined: score.combined,
            primary: score.primary,
            hit_q8: cache.is_some(),
            hit_legacy: cache.is_none() && known_legacy.is_some(),
        });
        Ok(member)
    }

    fn snapshot(&self, tier: &str) -> Result<Value> {
        let stem = format!("{}-{tier}", self.method.name());
        let best = self.winner.as_ref().expect("score the root first");
        fs::write(
            self.output.join(format!("{stem}.babel")),
            best.address.to_file(),
        )?;
        if let Some(fp32) = &self.winner_f32 {
            let data: Vec<_> = fp32.iter().flat_map(|v| v.to_le_bytes()).collect();
            fs::write(self.output.join(format!("{stem}.f32le")), data)?;
        }
        let cells = self.occupied.len();
        let qd: f64 = self.occupied.values().map(|(q, _)| q.primary).sum();
        let maps = self.shared.q8.capacity() * (size_of::<String>() + 64 + size_of::<Score>())
            + self.shared.legacy.capacity() * (size_of::<String>() + 64 + size_of::<Legacy>());
        let own = self.shared.scorer.owned_bytes()
            + maps
            + self.workspace
            + self.trace.capacity() * (size_of::<Event>() + 192)
            + (self.seen.capacity() + self.vectors.capacity()) * (size_of::<String>() + 64)
            + (self.occupied.len() + 1) * (PARAMETER_COUNT + size_of::<Member>());
        Ok(json!({
            "tier":tier,"candidates":self.trace.len(),"discovery_logits":self.trace.len()*DISCOVERY_CALLS,
            "discovery_prompt_bytes":self.trace.len()*self.bytes,
            "actual":self.actual,"trunk_setup":self.setup,"reuse":self.reuse,"timing":self.timing,
            "occupied":cells,"qd":qd,"mean_elite_quality":qd/cells as f64,"model_id":best.id,
            "discovery":best.score,"active_seconds":self.started.elapsed().as_secs_f64(),
            "unique_q8":self.seen.len(),"unique_fp32":self.vectors.len(),
            "accounted_workspace_bytes":own,
        }))
    }
}

fn conventional(
    run: &mut ArmRun,
    root: &BabelAddress,
    mask: &Mask,
    s: Stratum,
    limit: usize,
) -> Result<Vec<Value>> {
    let method = run.method;
    let map = matches!(method, Arm::Map | Arm::Improved);
    let mut cells = BTreeMap::<usize, Member>::new();
    let mut parents = Vec::<Member>::new();
    let description = mask.description();
    let mut recipe = MutationConfig::default();
    if s.scope != Scope::FullModel {
        recipe.tensors = description.mutable_tensors;
    }
    let mut snapshots = Vec::new();
    for seq in 0..limit {
        let started = Instant::now();
        let key = s.key();
        let seed = key.wrapping_add((seq as u32).wrapping_mul(0x9e37_79b9));
        let immigrant = method == Arm::Improved
            && seq >= 8
            && ((seq - 8) * 13 + parent_index(key ^ 0x494D_4D49, 0, 20)) % 20 < 10;
        let (candidate, origin, parent) = if seq == 0 {
            (root.clone(), "root", None)
        } else if seq < 8 || method == Arm::Random || immigrant {
            (
                mask.project(
                    root,
                    generate(Distribution::ArchitectureAware, u64::from(seed)),
                ),
                "newcomer",
                None,
            )
        } else {
            let parent = if map {
                let i = parent_index(key, seq as u32, cells.len());
                cells.values().nth(i).unwrap()
            } else {
                &parents[parent_index(key, seq as u32, parents.len())]
            };
            let (count, strength, op) = if method == Arm::Multi {
                match parent_index(key ^ 0x4D55_4C54, seq as u32, 10) {
                    0..=5 => (17, 8, "local"),
                    6..=8 => (108, 16, "medium"),
                    _ => (5414, 32, "jump"),
                }
            } else {
                (17, 8, "local")
            };
            recipe.max_changes = count;
            recipe.rate = count as f64 / description.mutable_parameters as f64;
            recipe.strength = strength;
            let (child, changes) = mutate(&parent.address, &recipe, u64::from(seed))?;
            assert_eq!(changes.len(), count);
            (child, op, Some(parent.id.clone()))
        };
        assert!(mask.same_frozen(root, &candidate));
        run.timing.proposal_seconds += started.elapsed().as_secs_f64();
        let member = run.measure(
            candidate,
            None,
            origin,
            (seq != 0).then_some(u64::from(seed)),
            parent,
        )?;
        let update = Instant::now();
        if map {
            let cell = member.score.legacy.cell;
            if cells
                .get(&cell)
                .is_none_or(|old| legacy_rank(&member, old).is_gt())
            {
                cells.insert(cell, member);
            }
        } else if method != Arm::Random && parents.iter().all(|other| other.id != member.id) {
            let at = parents.partition_point(|p| legacy_rank(p, &member).is_gt());
            parents.insert(at, member);
            parents.truncate(8);
        }
        run.timing.parameter_update_seconds += update.elapsed().as_secs_f64();
        run.workspace = run
            .workspace
            .max((cells.len() + parents.len()) * (PARAMETER_COUNT + size_of::<Member>()));
        if seq + 1 == MAIN || seq + 1 == limit {
            let tier = if limit == PILOT {
                "pilot"
            } else if seq + 1 == MAIN {
                "main"
            } else {
                "extended"
            };
            snapshots.push(run.snapshot(tier)?);
        }
    }
    Ok(snapshots)
}

struct Perturbations<'a, 'run, 'bank> {
    run: &'a mut ArmRun<'run, 'bank>,
    root: &'a BabelAddress,
    initial: &'a [f32],
    converter: &'a mut Projector,
    elapsed: Duration,
    at: usize,
    seeds: [u64; POP],
    last: Instant,
    error: Option<String>,
}

impl Perturbations<'_, '_, '_> {
    fn evaluate(&mut self, vector: &[f32], origin: &'static str, seed: Option<u64>) -> Result<f64> {
        let project = Instant::now();
        self.converter.project(vector, self.initial, self.root)?;
        let address = self.converter.address().clone();
        self.run.timing.proposal_seconds += project.elapsed().as_secs_f64();
        let fp32 = (self.run.method == Arm::Fp32).then_some(vector);
        Ok(self
            .run
            .measure(address, fp32, origin, seed, None)?
            .score
            .combined)
    }
}

fn es(
    run: &mut ArmRun,
    root: &BabelAddress,
    mask: &Mask,
    s: Stratum,
    limit: usize,
) -> Result<(Vec<Value>, Vec<Value>)> {
    let recipe = Config {
        variant: if s.scope == Scope::FullModel {
            Variant::Basic
        } else {
            Variant::babel_mask(s.scope)
        },
        seed: 1_000_000 + u64::from(s.key()),
        population: POP,
        sigma: 0.015625,
        learning_rate: 0.25,
        workers: 1,
        memory_budget_bytes: 2 * 1024 * 1024,
    };
    let initial = decoded_center(root);
    let mut engine = Engine::new(recipe, initial.clone())?;
    let mut converter = Projector::new(root, mask.mutable_ranges())?;
    let outer = run.method;
    run.workspace = engine.memory_bytes() + PARAMETER_COUNT * (3 * size_of::<f32>() + 1);
    let mut state = Perturbations {
        run,
        root,
        initial: &initial,
        converter: &mut converter,
        elapsed: Duration::ZERO,
        at: 0,
        seeds: [0; POP],
        last: Instant::now(),
        error: None,
    };
    state.evaluate(engine.center(), "root", None)?;
    let mut snapshots = Vec::new();
    let mut reports = Vec::new();
    while state.run.trace.len() < limit {
        for i in 0..POP {
            state.seeds[i] = engine.perturbation(i)?.seed;
        }
        state.at = 0;
        state.elapsed = Duration::ZERO;
        let whole = Instant::now();
        let guard = Mutex::new(&mut state);
        let result = engine.step_with_projection(
            |w| {
                let timing = Instant::now();
                let mut slot = guard.lock().unwrap();
                let seed = slot.seeds[slot.at];
                slot.at += 1;
                let score = slot
                    .evaluate(w, "perturbation", Some(seed))
                    .unwrap_or_else(|e| {
                        slot.error = Some(e.to_string());
                        f64::NAN
                    });
                let scored = Instant::now();
                slot.last = scored;
                slot.elapsed += scored - timing;
                score
            },
            |_, next| {
                if outer == Arm::Projected {
                    let mut slot = guard.lock().unwrap();
                    slot.converter.project(next, &initial, root)?;
                    next.copy_from_slice(slot.converter.decoded());
                }
                Ok(())
            },
        );
        if let Some(error) = state.error.take() {
            return Err(error.into());
        }
        let result = result?;
        let updated = state.last.elapsed();
        state.run.timing.parameter_update_seconds += updated.as_secs_f64();
        state.run.timing.proposal_seconds += whole
            .elapsed()
            .saturating_sub(state.elapsed + updated)
            .as_secs_f64();
        state.evaluate(engine.center(), "center", None)?;
        reports.push(json!(result));
        let n = state.run.trace.len();
        if n == MAIN || n == limit {
            let tier = if limit == PILOT {
                "pilot"
            } else if n == MAIN {
                "main"
            } else {
                "extended"
            };
            snapshots.push(state.run.snapshot(tier)?);
        }
    }
    assert_eq!(state.run.trace.len(), limit);
    Ok((snapshots, reports))
}

fn run_stratum(work: &Path, stratum: Stratum, banks: &DiscoveryBanks, limit: usize) -> Result<()> {
    let dir = work.join(stratum.path());
    fs::create_dir_all(&dir)?;
    if dir.join("complete.json").exists() {
        return Ok(());
    }
    let root = encode_weights(&generate_weights(u64::from(stratum.seed)));
    let mask = Mask::new(stratum.scope);
    let scorer = Discovery::new(banks, &root, stratum.scope);
    let setup = scorer.setup;
    let mut shared = Shared {
        scorer,
        q8: HashMap::new(),
        legacy: HashMap::new(),
        fresh: banks.fresh_work(),
    };
    fs::write(dir.join("root.babel"), root.to_file())?;
    for arm in ARMS {
        let mut run = ArmRun::new(&mut shared, arm, &dir, banks.prompt_bytes, setup);
        let (snapshots, batch) = if arm.es() {
            es(&mut run, &root, &mask, stratum, limit)?
        } else {
            (
                conventional(&mut run, &root, &mask, stratum, limit)?,
                Vec::new(),
            )
        };
        save_json(
            &dir.join(format!("{}.json", arm.name())),
            &json!({
                "version":VERSION,"method":arm.name(),"benchmark":name(stratum.task),"scope":stratum.scope(),
                "seed":stratum.seed,"search_seed":stratum.key(),"es_seed":(arm.es()).then_some(1_000_000+u64::from(stratum.key())),
                "root_id":root.model_id(),"snapshots":snapshots,"batches":batch,"trace":run.trace,
            }),
        )?;
    }
    save_json(
        &dir.join("complete.json"),
        &json!({"version":VERSION,"arm_count":ARMS.len(),"candidates_per_arm":limit,
        "root_id":root.model_id(),"trunk_setup_once":setup,"frozen":mask.frozen_checksums(&root)}),
    )?;
    println!("Finished {}", stratum.path());
    Ok(())
}

pub(super) fn run(work: &Path, workers: usize, pilot: bool) -> Result<()> {
    let folder = work.join(if pilot { "pilot" } else { "runs" });
    fs::create_dir_all(&folder)?;
    let character = DiscoveryBanks::new(Benchmark::Character)?;
    let retrieval = DiscoveryBanks::new(Benchmark::Retrieval)?;
    let limit = if pilot { PILOT } else { EXTENDED };
    parallel(&strata(pilot), workers, |&s| {
        run_stratum(
            &folder,
            s,
            if s.task == Benchmark::Character {
                &character
            } else {
                &retrieval
            },
            limit,
        )
    })
}

pub(super) fn validate(work: &Path, workers: usize) -> Result<()> {
    let jobs: Vec<_> = strata(false)
        .into_iter()
        .flat_map(|s| ARMS.map(|a| (s, a)))
        .collect();
    let character = public_bank(Benchmark::Character)?;
    let retrieval = public_bank(Benchmark::Retrieval)?;
    parallel(&jobs, workers, |&(s, a)| {
        let dir = work.join("runs").join(s.path());
        if !dir.join("complete.json").is_file() {
            return Err("Finish discovery before validating a stratum.".into());
        }
        let bank = if s.task == Benchmark::Character {
            &character
        } else {
            &retrieval
        };
        let mut evaluator = BankEvaluator::new(bank);
        for tier in ["main", "extended"] {
            let stem = format!("{}-{tier}", a.name());
            let output = dir.join(format!("{stem}.validation.json"));
            if output.is_file() {
                continue;
            }
            let file = fs::read(dir.join(format!("{stem}.babel")))?;
            let candidate = BabelAddress::from_file(&file)?;
            let started = Instant::now();
            let assessment = evaluator.evaluate(&candidate, true)?;
            assert_eq!(assessment.work.head_readouts, VALIDATION_CALLS);
            save_json(
                &output,
                &json!({
                    "model_id":candidate.model_id(),"address_sha256":sha(&file),"tier":tier,
                    "seconds":started.elapsed().as_secs_f64(),"assessment":assessment,
                }),
            )?;
        }
        Ok(())
    })
}
