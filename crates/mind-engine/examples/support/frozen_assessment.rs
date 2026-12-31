//! Select discovery winners at the planned cutoff before opening any test bank.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use mind_engine::babel::{BabelAddress, BabelMind};
use mind_engine::evolution::{Archive, Score};
use mind_engine::guided::frozen_core::{self, BANK_COUNT, Benchmark};
use mind_engine::research_weights::statistics;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    CALLS, Milestone, Outcome, Result, SEEDS, TASKS, Trial, read, read_plan, revision, scope_name,
    task_name, write,
};

const VERSION: &str = "frozen-core-finalists-v1";
const PHASE71: &str = "phase-7.1";
const REFERENCE_ARMS: [&str; 3] = ["full", "frozen_core", "output_only"];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
enum Origin {
    Search {
        trial: String,
        group: String,
        index: usize,
        calls: u32,
        score: Box<Score>,
    },
    Trained {
        release: String,
        variant: String,
        fp32_sha256: String,
        training_git_commit: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Entrant {
    name: String,
    task: Benchmark,
    initialization_seed: String,
    model_id: String,
    origin: Origin,
}

#[derive(Serialize, Deserialize)]
struct Selection {
    version: String,
    search_git_commit: String,
    freeze_git_commit: String,
    seed: u32,
    rounds: u32,
    comparisons: u32,
    rule: String,
    entrants: Vec<Entrant>,
}

fn primary(score: &Score) -> f64 {
    score
        .frozen_core
        .as_ref()
        .and_then(|m| m.pair_exact)
        .unwrap_or(score.exact_rate)
}

fn better(candidate: &Milestone, previous: &Milestone) -> bool {
    primary(&candidate.score)
        .total_cmp(&primary(&previous.score))
        .then_with(|| candidate.score.value().total_cmp(&previous.score.value()))
        .then_with(|| previous.model_id.cmp(&candidate.model_id))
        .is_gt()
}

fn archived_finalist(
    dir: &Path,
    trial: &Trial,
    milestone: &Milestone,
) -> Result<(Entrant, BabelAddress)> {
    let archive_path = dir.join("trials").join(&trial.id).join("archive.json");
    let archive = Archive::from_json(&fs::read_to_string(archive_path)?)?;
    let config = trial
        .config
        .frozen_core
        .as_ref()
        .ok_or("Missing finalist settings.")?;
    if json!(archive.config) != json!(trial.config) {
        return Err("Archive uses a different trial design.".into());
    }
    let evaluated = (milestone.calls / CALLS) as usize;
    let records = archive
        .records
        .get(..evaluated)
        .ok_or("The milestone exceeds the recorded budget.")?;
    let (index, record) = records
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            b.score
                .value()
                .total_cmp(&a.score.value())
                .then_with(|| a.id.cmp(&b.id))
        })
        .ok_or("Missing discovery finalist.")?;
    if record.id != milestone.model_id || json!(record.score) != json!(milestone.score) {
        return Err("The milestone does not match the discovery archive.".into());
    }
    let finalist = Entrant {
        name: format!(
            "{}-{}-{}",
            task_name(config.benchmark),
            scope_name(config.scope),
            trial.group
        ),
        task: config.benchmark,
        initialization_seed: config.initialization_seed.clone(),
        model_id: record.id.clone(),
        origin: Origin::Search {
            trial: trial.id.clone(),
            group: trial.group.clone(),
            index,
            calls: milestone.calls,
            score: Box::new(record.score.clone()),
        },
    };
    Ok((finalist, archive.restore(index)?))
}

fn release_references(source: &Path) -> Result<Vec<(Entrant, BabelAddress)>> {
    let summary: Value = read(&source.join("summary.json"))?;
    let trials = summary["trials"]
        .as_array()
        .ok_or("Phase 7.1 summary has no trials.")?;
    let mut trained = Vec::new();
    for task in TASKS {
        let family = if task == Benchmark::Character {
            "copy"
        } else {
            "retrieve"
        };
        for seed in SEEDS {
            for variant in REFERENCE_ARMS {
                let path = source.join(family).join(seed).join(variant);
                let address = BabelAddress::from_file(&fs::read(path.join("model.babel"))?)?;
                let training: Value = read(&path.join("training.json"))?;
                let row = trials
                    .iter()
                    .find(|r| {
                        r["task"] == family
                            && r["seed"].as_u64() == seed.parse::<u64>().ok()
                            && r["variant"] == variant
                    })
                    .ok_or("Missing trained reference in the Phase 7.1 release summary.")?;
                let id = address.model_id();
                if row["q8_id"] != id
                    || row["fp32_weight_hash"] != training["fp32_weight_hash"]
                    || row["stage"] != "trained"
                    || training["stage"] != "trained"
                {
                    return Err(
                        "Trained checkpoint differs from the Phase 7.1 release provenance.".into(),
                    );
                }
                let entrant = Entrant {
                    name: format!(
                        "{}-trained-{}-{seed}",
                        task_name(task),
                        variant.replace('_', "-")
                    ),
                    task,
                    initialization_seed: seed.into(),
                    model_id: id,
                    origin: Origin::Trained {
                        release: PHASE71.into(),
                        variant: variant.into(),
                        fp32_sha256: training["fp32_weight_hash"]
                            .as_str()
                            .ok_or("Missing checkpoint hash.")?
                            .into(),
                        training_git_commit: training["git_commit"]
                            .as_str()
                            .ok_or("Missing training revision.")?
                            .into(),
                    },
                };
                trained.push((entrant, address));
            }
        }
    }
    Ok(trained)
}

pub(super) fn freeze(dir: &Path, refs: &Path) -> Result<()> {
    let plan = read_plan(dir)?;
    let mut groups = BTreeMap::<String, (Trial, Milestone)>::new();
    for trial in &plan.trials {
        let mut outcome: Outcome = read(&dir.join("trials").join(&trial.id).join("metrics.json"))?;
        if json!(outcome.trial) != json!(trial)
            || outcome.stop != "inference_budget"
            || outcome
                .milestones
                .iter()
                .map(|m| m.calls)
                .ne(trial.budgets.iter().copied())
        {
            return Err(format!("Incomplete comparison budgets for {}.", trial.id).into());
        }
        if trial.group == "repeat" {
            continue;
        }
        let milestone = outcome.milestones.remove(2);
        let config = trial.config.frozen_core.as_ref().unwrap();
        let key = format!(
            "{}-{}-{}",
            task_name(config.benchmark),
            scope_name(config.scope),
            trial.group
        );
        if groups
            .get(&key)
            .is_none_or(|(_, previous)| better(&milestone, previous))
        {
            groups.insert(key, (trial.clone(), milestone));
        }
    }
    let mut entries = groups
        .values()
        .map(|(trial, m)| archived_finalist(dir, trial, m))
        .collect::<Result<Vec<_>>>()?;
    entries.extend(release_references(refs)?);
    let finalists = dir.join("finalists");
    if finalists.exists() {
        return Err("The Phase 7.2 addresses are already frozen.".into());
    }
    let pending = dir.join(format!(".finalists-{}", std::process::id()));
    fs::create_dir(&pending)?;
    for (entrant, address) in &entries {
        fs::write(
            pending.join(format!("{}.babel", entrant.name)),
            address.to_file(),
        )?;
    }
    let selection = Selection {
        version: VERSION.into(),
        search_git_commit: plan.git_commit,
        freeze_git_commit: revision()?,
        seed: plan.test_seed,
        rounds: plan.test_tags,
        comparisons: entries.len() as u32 * BANK_COUNT,
        rule: plan.finalist_rule,
        entrants: entries.into_iter().map(|(e, _)| e).collect(),
    };
    write(&pending.join("selection.json"), &selection)?;
    let cores = SEEDS.into_iter().map(|seed| -> Result<_> {
        let address = mind_engine::babel::encode_weights(&mind_engine::generate_weights(seed.parse()?));
        let stats = statistics(&address);
        let projections: Vec<_> = stats.tensors.into_iter().filter(|t| t.info.name.starts_with("blocks.layers.") && t.info.shape.len() == 2).collect();
        let count = projections.iter().map(|t| t.stats.count).sum::<usize>();
        let squared = projections.iter().map(|t| t.stats.l2_norm.powi(2)).sum::<f64>();
        Ok(json!({"initialization_seed": seed, "model_id": address.model_id(), "projection_rms": (squared / count as f64).sqrt(), "projections": projections}))
    }).collect::<Result<Vec<_>>>()?;
    write(&pending.join("cores.json"), &cores)?;
    fs::rename(pending, finalists)?;
    println!(
        "{} addresses frozen for {} bank comparisons.",
        selection.entrants.len(),
        selection.comparisons
    );
    Ok(())
}

pub(super) fn assess(dir: &Path) -> Result<()> {
    let input = dir.join("finalists");
    let selection: Selection = read(&input.join("selection.json"))?;
    let plan = read_plan(dir)?;
    if selection.version != VERSION
        || selection.rounds != plan.test_tags
        || selection.seed != plan.test_seed
        || selection.comparisons != selection.entrants.len() as u32 * BANK_COUNT
    {
        return Err("Assessment and frozen selection differ from the study design.".into());
    }
    let output = dir.join("assessments");
    fs::create_dir_all(&output)?;
    let git_commit = revision()?;
    let mut names = BTreeSet::new();
    for entrant in selection.entrants {
        if !names.insert(entrant.name.clone())
            || !entrant
                .name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err("Invalid or duplicated finalist name.".into());
        }
        let address =
            BabelAddress::from_file(&fs::read(input.join(format!("{}.babel", entrant.name)))?)?;
        if address.model_id() != entrant.model_id {
            return Err("A finalist address changed after the freeze.".into());
        }
        let path = output.join(format!("{}.json", entrant.name));
        if path.exists() {
            let old: Value = read(&path)?;
            if old["entrant"] != json!(entrant)
                || old["report"]["comparisons"] != selection.comparisons
            {
                return Err("Existing assessment differs from the frozen design.".into());
            }
            continue;
        }
        let now = Instant::now();
        let report = frozen_core::assess(
            &BabelMind::new(address),
            entrant.task,
            selection.seed,
            selection.rounds,
            selection.comparisons,
            false,
        )?;
        write(
            &path,
            &json!({"git_commit": git_commit, "runtime": plan.runtime, "entrant": entrant,
            "assessment_seconds": now.elapsed().as_secs_f64(), "report": report}),
        )?;
        println!("Assessed {}", entrant.name);
    }
    Ok(())
}
