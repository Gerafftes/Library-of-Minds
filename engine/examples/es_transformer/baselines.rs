//! Q8 baselines at the fitted ES cost and byte-exact replay of matched Experiment T incumbents.

use super::{
    BTreeSet, BabelAddress, Bank, Benchmark, Distribution, Evaluator, Path, RECIPES, Result, Root,
    Score, Selection, Stage, VERSION, Value, decoded_center, emit, preflight, read_address, roots,
};
use mind_engine::behavior::parent_index;
use mind_engine::research_weights::{MutationConfig, generate, mutate};
use serde::Deserialize;
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering as AtomicOrder},
};
use std::{cmp::Ordering, fs};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    Random,
    Evolution,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Self::Random => "random_search",
            Self::Evolution => "standard_evolution",
        }
    }
}

struct Member {
    address: BabelAddress,
    score: Score,
    id: String,
}

fn rank(a: &Member, b: &Member) -> Ordering {
    a.score
        .combined
        .total_cmp(&b.score.combined)
        .then(b.id.cmp(&a.id))
}

fn run_arm(
    work: &Path,
    root: &Root,
    method: Method,
    cuts: &[usize],
    banks: (&Bank, &Bank),
) -> Result<Value> {
    let (discovery, validation) = banks;
    let mut objective = Evaluator::new(discovery, &root.address, false);
    let mut best: Option<Arc<Member>> = None;
    let mut population: Vec<Arc<Member>> = Vec::new();
    let mut kept = Vec::new();
    let budget = *cuts.last().ok_or("Missing fitted baseline budget.")?;
    let mut trace = Vec::with_capacity(budget);
    for sequence in 0..budget as u32 {
        let seed = (root.seed as u32).wrapping_add(sequence.wrapping_mul(0x9e37_79b9));
        let (address, origin) = if sequence == 0 {
            (root.address.clone(), json!({"kind":"untrained_root"}))
        } else if sequence < 8 || method == Method::Random {
            (
                generate(Distribution::ArchitectureAware, u64::from(seed)),
                json!({"kind":"sample","seed":seed}),
            )
        } else {
            let parent = &population[parent_index(root.seed as u32, sequence, population.len())];
            let config = MutationConfig {
                rate: 17.0 / mind_engine::PARAMETER_COUNT as f64,
                max_changes: 17,
                strength: 8,
                ..MutationConfig::default()
            };
            let (child, changes) = mutate(&parent.address, &config, u64::from(seed))?;
            (
                child,
                json!({"kind":"mutation","seed":seed,"parent_id":parent.id,"changes":changes}),
            )
        };
        let score = Score::from(objective.score(&decoded_center(&address))?);
        let member = Arc::new(Member {
            id: address.model_id(),
            address,
            score,
        });
        if best.as_ref().is_none_or(|b| rank(&member, b).is_gt()) {
            best = Some(member.clone());
        }
        if method == Method::Evolution && !population.iter().any(|p| p.id == member.id) {
            let position = population.partition_point(|p| rank(p, &member).is_gt());
            population.insert(position, member.clone());
            population.truncate(8);
        }
        let ordinal = sequence as usize + 1;
        let incumbent = best.as_ref().unwrap();
        trace.push(
            json!({"ordinal":ordinal,"id":member.id,"score":member.score,
            "incumbent_id":incumbent.id,"origin":origin}),
        );
        if cuts.contains(&ordinal) {
            kept.push((ordinal, incumbent.clone()));
        }
    }
    let mut validation_eval = Evaluator::new(validation, &root.address, false);
    let curve: Vec<_> = kept
        .iter()
        .map(|(n, best)| -> Result<Value> {
            let value = Score::from(validation_eval.score(&decoded_center(&best.address))?);
            Ok(
                json!({"evaluations":n,"logits":n*discovery.rows().count(),"q8_id":best.id,
            "validation":{"q8":value},"discovery":best.score}),
            )
        })
        .collect::<Result<_>>()?;
    let best = best.unwrap();
    fs::write(
        work.join("models")
            .join(format!("untrained-{}-{}.babel", root.name, method.name())),
        best.address.to_file(),
    )?;
    Ok(json!({
        "type":"baseline","version":VERSION,"stage":"untrained","root":root.name,"root_id":root.address.model_id(),
        "method":method.name(),"search_seed":root.seed,"evaluations":budget,"optimization_logits":budget*discovery.rows().count(),
        "validation_logits":kept.len()*validation.rows().count(),"curve":curve,"trace":trace,"incumbent_q8_id":best.id,
    }))
}

pub(super) fn untrained(work: &Path, workers: usize) -> Result<()> {
    if !(1..=8).contains(&workers) {
        return Err("Choose one to eight trial workers.".into());
    }
    let stage = Stage::Untrained;
    let selection: Selection =
        serde_json::from_slice(&fs::read(work.join("selected-untrained.json"))?)?;
    if selection.stage != stage {
        return Err("Untrained baselines require the untrained pilot selection.".into());
    }
    let population = RECIPES
        .get(selection.recipe_index)
        .ok_or("Unknown untrained recipe.")?
        .population;
    let rounds = (stage.cap(false) - 1) / (population + 1);
    let discovery = Bank::discovery(Benchmark::Character, preflight::DISCOVERY_SEED);
    let validation = stage.evaluation_bank(false)?;
    let mut cuts = vec![1];
    for iteration in (1..=rounds).filter(|n| *n == rounds || [1, 2, 4, 8, 16, 32].contains(n)) {
        cuts.push(1 + iteration * (population + 1));
    }
    let cohort = roots(work, stage, false)?;
    let methods = [Method::Random, Method::Evolution];
    let jobs: Vec<_> = cohort
        .iter()
        .flat_map(|root| methods.into_iter().map(move |method| (root, method)))
        .collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(&(root, method)) =
                        jobs.get(next.fetch_add(1, AtomicOrder::Relaxed))
                    {
                        emit(&run_arm(
                            work,
                            root,
                            method,
                            &cuts,
                            (&discovery, &validation),
                        )?)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle.join().map_err(|_| "Baseline worker panicked.")??;
        }
        Ok(())
    })
}

#[derive(Deserialize)]
struct Matched {
    start: String,
    group: String,
    method: String,
    evaluations: usize,
    model_id: String,
}

pub(super) fn recovery(work: &Path) -> Result<()> {
    let rows: Vec<Matched> = serde_json::from_slice(&fs::read(work.join("t-matched.json"))?)?;
    let bank = Stage::Recovery.evaluation_bank(false)?;
    let anchor = read_address(&work.join("head-226.babel"))?;
    let mut evaluator = Evaluator::new(&bank, &anchor, true);
    let mut seen = BTreeSet::new();
    for item in rows {
        if item.model_id.len() != 64 || !item.model_id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Invalid T incumbent ID.".into());
        }
        let address = read_address(
            &work
                .join("t-checkpoints")
                .join(format!("{}.babel", item.model_id)),
        )?;
        if address.model_id() != item.model_id
            || !seen.insert((item.start.clone(), item.method.clone(), item.evaluations))
        {
            return Err("Invalid or repeated matched T checkpoint.".into());
        }
        let score = Score::from(evaluator.score(&decoded_center(&address))?);
        emit(
            &json!({"type":"t_matched","start":item.start,"group":item.group,"method":item.method,
            "evaluations":item.evaluations,"logits":96*item.evaluations,
            "q8_id":item.model_id,"q8":score,"validation_logits":bank.rows().count()}),
        )?;
    }
    Ok(())
}
