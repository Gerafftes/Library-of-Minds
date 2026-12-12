//! Experiment X uses the Phase 7.3 archive semantics for passive comparisons.

use mind_engine::babel::{BabelAddress, BabelMind, encode_weights};
use mind_engine::behavior::experiment::{
    Banks, Evaluator, LOGITS_PER_CANDIDATE, Observation, historical_suite,
};
use mind_engine::behavior::{Config, Limits, Method, Run, cell_index, parent_index};
use mind_engine::benchmark::retrieval::{Bank, fitness};
use mind_engine::generate_weights;
use mind_engine::guided::frozen_core::Benchmark;
use mind_engine::guided::parameter_mask::{Mask, Scope};
use mind_engine::research_weights::{Distribution, MutationConfig, generate, mutate_audited};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrder};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const VERSION: &str = "phase-7.4-atlas-x-v1";
const WARM: usize = 8;
const CANDIDATES: usize = 208;
const TASKS: [Benchmark; 2] = [Benchmark::Character, Benchmark::Retrieval];
const SCOPES: [Scope; 3] = [Scope::FullModel, Scope::FrozenCore, Scope::OutputOnly];
const SEEDS: [u32; 2] = [226, 7];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Grid {
    Primary,
    Fine,
    Answer,
}

#[derive(Clone, Copy)]
enum Mutation {
    Local,
    Multi,
    Count,
    Strength,
}

#[derive(Clone, Copy)]
struct Arm {
    name: &'static str,
    method: Method,
    mutation: Mutation,
    rate: usize,
    grid: Grid,
    balanced_parent: bool,
    combined_elite: bool,
}

const MAP: Arm = Arm {
    name: "map_original",
    method: Method::MapElites,
    mutation: Mutation::Local,
    rate: 0,
    grid: Grid::Primary,
    balanced_parent: false,
    combined_elite: false,
};
const ARMS: [Arm; 15] = [
    Arm {
        name: "random",
        method: Method::RandomSearch,
        rate: 100,
        ..MAP
    },
    Arm {
        name: "standard",
        method: Method::StandardEvolution,
        ..MAP
    },
    MAP,
    Arm {
        name: "map_multi",
        mutation: Mutation::Multi,
        ..MAP
    },
    Arm {
        name: "map_i10",
        rate: 10,
        ..MAP
    },
    Arm {
        name: "map_i25",
        rate: 25,
        ..MAP
    },
    Arm {
        name: "map_i50",
        rate: 50,
        ..MAP
    },
    Arm {
        name: "standard_multi",
        method: Method::StandardEvolution,
        mutation: Mutation::Multi,
        ..MAP
    },
    Arm {
        name: "map_multi_i25",
        mutation: Mutation::Multi,
        rate: 25,
        ..MAP
    },
    Arm {
        name: "map_count",
        mutation: Mutation::Count,
        ..MAP
    },
    Arm {
        name: "map_strength",
        mutation: Mutation::Strength,
        ..MAP
    },
    Arm {
        name: "map_balance",
        balanced_parent: true,
        ..MAP
    },
    Arm {
        name: "map_fine",
        grid: Grid::Fine,
        ..MAP
    },
    Arm {
        name: "map_answer",
        grid: Grid::Answer,
        ..MAP
    },
    Arm {
        name: "map_combined",
        combined_elite: true,
        ..MAP
    },
];

fn task_name(task: Benchmark) -> &'static str {
    match task {
        Benchmark::Character => "character",
        Benchmark::Retrieval => "retrieval",
    }
}

fn scope_name(scope: Scope) -> &'static str {
    match scope {
        Scope::FullModel => "full_model",
        Scope::FrozenCore => "frozen_core",
        Scope::OutputOnly => "output_only",
    }
}

#[derive(Clone, Copy)]
struct Stratum {
    task: Benchmark,
    scope: Scope,
    seed: u32,
}

impl Stratum {
    fn name(self) -> String {
        format!(
            "{}-{}-{}",
            task_name(self.task),
            scope_name(self.scope),
            self.seed
        )
    }

    fn search_seed(self) -> u32 {
        81_000 + 16 * self.seed + u32::from(self.task == Benchmark::Retrieval)
    }
}

fn strata() -> Vec<Stratum> {
    TASKS
        .into_iter()
        .flat_map(|task| {
            SCOPES
                .into_iter()
                .flat_map(move |scope| SEEDS.map(|seed| Stratum { task, scope, seed }))
        })
        .collect()
}

fn bin(value: f64, side: usize) -> usize {
    (1..side)
        .take_while(|&cut| value >= cut as f64 / side as f64)
        .count()
}

impl Grid {
    fn cell(self, score: &Observation) -> usize {
        match self {
            Self::Primary => cell_index(score.diversity, score.reaction).unwrap(),
            Self::Fine => 20 * bin(score.reaction, 20) + bin(score.diversity, 20),
            Self::Answer => 10 * bin(score.conditional_accuracy, 10) + bin(score.answer_mass, 10),
        }
    }
}

fn sample_seed(search_seed: u32, sequence: usize) -> u32 {
    search_seed.wrapping_add((sequence as u32).wrapping_mul(0x9e37_79b9))
}

fn immigrant(search_seed: u32, sequence: usize, rate: usize) -> bool {
    let phase = parent_index(search_seed ^ 0x494D_4D49, 0, 20);
    ((sequence - WARM) * 13 + phase) % 20 < rate / 5
}

impl Mutation {
    fn dose(self, search_seed: u32, sequence: usize) -> (&'static str, usize, u8) {
        match self {
            Self::Count => ("count_108x8", 108, 8),
            Self::Strength => ("strength_17x32", 17, 32),
            Self::Multi => match parent_index(search_seed ^ 0x4D55_4C54, sequence as u32, 10) {
                0..=5 => ("local_17x8", 17, 8),
                6..=8 => ("medium_108x16", 108, 16),
                _ => ("jump_5414x32", 5414, 32),
            },
            Self::Local => ("local_17x8", 17, 8),
        }
    }
}

struct Member {
    id: String,
    address: BabelAddress,
    score: Rc<Observation>,
}

fn rank(a: &Member, b: &Member, combined: bool) -> Ordering {
    let merit = if combined {
        a.score
            .corrected
            .combined
            .total_cmp(&b.score.corrected.combined)
    } else {
        a.score.legacy.compare(b.score.legacy)
    };
    merit.then(b.id.cmp(&a.id))
}

fn place(
    grid: &mut BTreeMap<usize, Rc<Member>>,
    cell: usize,
    candidate: &Rc<Member>,
    combined: bool,
) {
    if grid
        .get(&cell)
        .is_none_or(|old| rank(candidate, old, combined).is_gt())
    {
        grid.insert(cell, candidate.clone());
    }
}

#[derive(Default)]
struct Parents {
    active: BTreeMap<usize, Rc<Member>>,
    visits: BTreeMap<usize, usize>,
    population: Vec<Rc<Member>>,
}

impl Parents {
    fn pick(&mut self, arm: Arm, seed: u32, sequence: usize) -> (Rc<Member>, Option<usize>) {
        let sequence = sequence as u32;
        if arm.method == Method::StandardEvolution {
            return (
                self.population[parent_index(seed, sequence, self.population.len())].clone(),
                None,
            );
        }
        let cells: Vec<_> = if arm.balanced_parent {
            let count = |key| self.visits.get(&key).copied().unwrap_or_default();
            let least = self.active.keys().copied().map(count).min().unwrap();
            self.active
                .keys()
                .copied()
                .filter(|&key| count(key) == least)
                .collect()
        } else {
            self.active.keys().copied().collect()
        };
        let cell = cells[parent_index(seed, sequence, cells.len())];
        *self.visits.entry(cell).or_default() += 1;
        (self.active[&cell].clone(), Some(cell))
    }

    fn retain(&mut self, arm: Arm, member: &Rc<Member>) {
        match arm.method {
            Method::MapElites => place(
                &mut self.active,
                arm.grid.cell(&member.score),
                member,
                arm.combined_elite,
            ),
            Method::StandardEvolution => {
                if self.population.iter().all(|other| other.id != member.id) {
                    let index = self
                        .population
                        .partition_point(|other| rank(other, member, false).is_gt());
                    self.population.insert(index, member.clone());
                    self.population.truncate(8);
                }
            }
            Method::RandomSearch => {}
        }
    }
}

struct Shared<'a> {
    root: &'a BabelAddress,
    mask: Mask,
    tensors: Vec<String>,
    mutable_count: usize,
    evaluator: Evaluator<'a>,
    observations: BTreeMap<String, Rc<Observation>>,
}

impl Shared<'_> {
    fn propose(
        &self,
        arm: Arm,
        key: u32,
        sequence: usize,
        parents: &mut Parents,
    ) -> Result<(BabelAddress, Value, Option<Rc<Member>>)> {
        let seed = sample_seed(key, sequence);
        if sequence == 0 {
            return Ok((self.root.clone(), json!({"operator":"root"}), None));
        }
        if sequence < WARM || immigrant(key, sequence, arm.rate) {
            let child = self.mask.project(
                self.root,
                generate(Distribution::ArchitectureAware, u64::from(seed)),
            );
            let operator = if sequence < WARM {
                "warm_sample"
            } else {
                "immigrant"
            };
            return Ok((child, json!({"operator":operator,"seed":seed}), None));
        }
        let (parent, active_cell) = parents.pick(arm, key, sequence);
        let (operator, count, strength) = arm.mutation.dose(key, sequence);
        let config = MutationConfig {
            rate: count as f64 / self.mutable_count as f64,
            max_changes: count,
            strength,
            tensors: self.tensors.clone(),
            ..MutationConfig::default()
        };
        let (child, changes, audit) = mutate_audited(&parent.address, &config, u64::from(seed))?;
        assert_eq!(changes.len(), count);
        let l1: usize = changes
            .iter()
            .map(|c| usize::from(c.before.abs_diff(c.after)))
            .sum();
        let realized = changes.iter().filter(|c| c.before != c.after).count();
        let provenance = json!({
            "operator":operator,"seed":seed,"requested_count":count,"strength":strength,
            "parent_id":parent.id,"active_parent_cell":active_cell,
            "changed_codes":realized,"signed_l1":l1,"audit":audit,
        });
        Ok((child, provenance, Some(parent)))
    }
}

fn save_json(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec(value)?)?;
    Ok(())
}

fn run_arm(
    folder: &Path,
    stratum: Stratum,
    banks: &Banks,
    arm: Arm,
    shared: &mut Shared,
) -> Result<()> {
    let started = Instant::now();
    let key = stratum.search_seed();
    let mut passive = BTreeMap::new();
    let mut parents = Parents::default();
    let mut trace = Vec::new();
    let mut best: Option<Rc<Member>> = None;
    let mut unique = BTreeSet::new();
    let before = shared.observations.len();
    for sequence in 0..CANDIDATES {
        let (address, origin, parent) = shared.propose(arm, key, sequence, &mut parents)?;
        assert!(shared.mask.same_frozen(shared.root, &address));
        let id = address.model_id();
        let reused = shared.observations.contains_key(&id);
        let score = if let Some(saved) = shared.observations.get(&id) {
            saved.clone()
        } else {
            let score = Rc::new(shared.evaluator.observe(&BabelMind::new(address.clone()))?);
            shared.observations.insert(id.clone(), score.clone());
            score
        };
        let cell = Grid::Primary.cell(&score);
        let member = Rc::new(Member { id, address, score });
        let parent_cell = parent.as_ref().map(|p| Grid::Primary.cell(&p.score));
        let changed_bytes = parent.as_ref().map(|p| {
            p.score
                .legacy_bytes
                .iter()
                .zip(&member.score.legacy_bytes)
                .filter(|(a, b)| a != b)
                .count()
        });
        let new_cell = !passive.contains_key(&cell);
        unique.insert(member.id.clone());
        place(&mut passive, cell, &member, false);
        parents.retain(arm, &member);
        if best.as_ref().is_none_or(|b| rank(&member, b, true).is_gt()) {
            best = Some(member.clone());
        }
        trace.push(json!({
            "ordinal":sequence+1,"id":member.id,"origin":origin,"profile":&*member.score,
            "cell":cell,"new_primary_cell":new_cell,"occupied":passive.len(),
            "parent_cell":parent_cell,"changed_legacy_bytes":changed_bytes,"profile_cache_hit":reused,
        }));
    }
    let measured = shared.observations.len() - before;
    let best = best.unwrap();
    let elites: BTreeMap<_, _> = passive
        .iter()
        .map(|(&cell, entrant)| (cell, &entrant.id))
        .collect();
    let actual_transformers = if stratum.scope == Scope::OutputOnly {
        0
    } else {
        measured * LOGITS_PER_CANDIDATE
    };
    fs::write(
        folder.join(format!("{}.babel", arm.name)),
        best.address.to_file(),
    )?;
    save_json(
        &folder.join(format!("{}.json", arm.name)),
        &json!({
            "version":VERSION,"benchmark":task_name(stratum.task),"scope":scope_name(stratum.scope),
            "initialization":stratum.seed,"search_seed":key,"method":arm.name,"rate":arm.rate,
            "root_id":shared.root.model_id(),"winner_id":best.id,"occupied":passive.len(),"elites":elites,
            "unique_addresses":unique.len(),"elapsed_seconds":started.elapsed().as_secs_f64(),
            "work":{
                "candidates":CANDIDATES,"logical_logits":CANDIDATES*LOGITS_PER_CANDIDATE,
                "logical_prompt_bytes":CANDIDATES*banks.prompt_bytes(),"profile_cache_hits":CANDIDATES-measured,
                "physical_head_readouts":measured*LOGITS_PER_CANDIDATE,"transformer_calls":actual_transformers,
                "transformer_prompt_bytes":if actual_transformers==0 {0} else {measured*banks.prompt_bytes()},
            },
            "trace":trace,
        }),
    )
}

fn run_stratum(work: &Path, stratum: Stratum) -> Result<()> {
    let folder = work.join("runs").join(stratum.name());
    fs::create_dir_all(&folder)?;
    let banks = Banks::new(stratum.task)?;
    let root = encode_weights(&generate_weights(u64::from(stratum.seed)));
    let mind = BabelMind::new(root.clone());
    let mask = Mask::new(stratum.scope);
    let description = mask.description();
    fs::write(folder.join("root.babel"), root.to_file())?;
    let mut shared = Shared {
        root: &root,
        mask,
        tensors: if stratum.scope == Scope::FullModel {
            vec![]
        } else {
            description.mutable_tensors.clone()
        },
        mutable_count: description.mutable_parameters,
        evaluator: Evaluator::new(&banks, &mind, stratum.scope),
        observations: BTreeMap::new(),
    };
    let setup = if stratum.scope == Scope::OutputOnly {
        LOGITS_PER_CANDIDATE
    } else {
        0
    };
    save_json(
        &folder.join("stratum.json"),
        &json!({
            "root":root.model_id(),"description":description,
            "frozen":shared.mask.frozen_checksums(&root),"position_probes":banks.position_probes(),
            "setup_transformer_calls":setup,"setup_prompt_bytes":if setup==0 {0} else {banks.prompt_bytes()},
            "prompts_bytes_per_candidate":banks.prompt_bytes(),
        }),
    )?;
    for arm in ARMS {
        run_arm(&folder, stratum, &banks, arm, &mut shared)?;
    }
    println!("Finished {}", stratum.name());
    Ok(())
}

fn parallel<T: Sync>(
    items: &[T],
    workers: usize,
    f: impl Fn(&T) -> Result<()> + Sync,
) -> Result<()> {
    if !(1..=10).contains(&workers) {
        return Err("Choose one to ten trial workers.".into());
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(items.len()))
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(item) = items.get(next.fetch_add(1, AtomicOrder::Relaxed)) {
                        f(item)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "Experiment X trial worker failed.")??;
        }
        Ok(())
    })
}

fn validate(work: &Path, workers: usize) -> Result<()> {
    let jobs: Vec<_> = strata()
        .into_iter()
        .flat_map(|s| ARMS.map(|a| (s, a)))
        .collect();
    let character = Bank::validation_prefix(Benchmark::Character, 74_970, 128)?;
    let retrieval = Bank::validation_prefix(Benchmark::Retrieval, 74_971, 16)?;
    parallel(&jobs, workers, |&(stratum, arm)| {
        let folder = work.join("runs").join(stratum.name());
        let address =
            BabelAddress::from_file(&fs::read(folder.join(format!("{}.babel", arm.name)))?)?;
        let bank = if stratum.task == Benchmark::Character {
            &character
        } else {
            &retrieval
        };
        let model = BabelMind::new(address);
        let (score, outputs) = fitness::evaluate(bank, &model);
        save_json(
            &folder.join(format!("{}.validation.json", arm.name)),
            &json!({
                "id":model.model_id(),"logits":outputs.len(),"scores":score,"bytes":outputs,
                "tags":bank.tags().len(),
            }),
        )
    })
}

fn replay_history(work: &Path, workers: usize) -> Result<()> {
    let jobs: Vec<_> = TASKS
        .into_iter()
        .flat_map(|task| [Method::RandomSearch, Method::MapElites].map(|m| (task, m)))
        .collect();
    parallel(&jobs, workers, |&(task, method)| {
        let mut run = Run::search(
            historical_suite(task),
            Config {
                method,
                scope: Scope::FullModel,
                initialization_seed: "226".into(),
                search_seed: 73001,
                distribution: Distribution::ArchitectureAware,
                initial_population: 8,
                mutation_count: 17,
                mutation_strength: 8,
            },
            99_984,
            Limits::default(),
        )?;
        let mut rows = Vec::new();
        for t in 1..=2_083 {
            assert!(run.step()?);
            if [208, 2_083].contains(&t) {
                rows.push(json!({
                    "benchmark":task_name(task), "method":method, "scope":"full_model", "root_seed":226,
                    "logical_calls":48*t, "stats":run.atlas().stats(),
                }));
            }
        }
        let method_name = if method == Method::RandomSearch {
            "random_search"
        } else {
            "map_elites"
        };
        save_json(
            &work.join(format!("historical-{}-{method_name}.json", task_name(task))),
            &json!(rows),
        )
    })
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [command, root, workers] = arguments.as_slice() else {
        return Err("Use atlas_x run|validate|historical WORK WORKERS.".into());
    };
    let work = Path::new(root);
    let workers = workers.parse()?;
    match command.as_str() {
        "run" => parallel(&strata(), workers, |&stratum| run_stratum(work, stratum)),
        "validate" => validate(work, workers),
        "historical" => replay_history(work, workers),
        _ => Err("Use run, validate, or historical.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immigrant_schedules_are_exact_and_nested_after_shared_warmup() {
        for s in strata() {
            for rate in [0, 10, 25, 50, 100] {
                let selected = (WARM..CANDIDATES)
                    .filter(|&n| immigrant(s.search_seed(), n, rate))
                    .count();
                assert_eq!(selected, (CANDIDATES - WARM) * rate / 100);
            }
            for i in WARM..CANDIDATES {
                if immigrant(s.search_seed(), i, 10) {
                    assert!(immigrant(s.search_seed(), i, 25));
                }
                if immigrant(s.search_seed(), i, 25) {
                    assert!(immigrant(s.search_seed(), i, 50));
                }
            }
        }
    }
}
