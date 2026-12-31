//! Open Experiment Y's frozen deck against the privately committed banks.

use mind_engine::babel::BabelAddress;
use mind_engine::behavior::final_eval::{BankEvaluator, Work};
use mind_engine::benchmark::retrieval::{Bank, Condition, VERSION as DATASET, preflight};
use mind_engine::guided::frozen_core::Benchmark;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const VERSION: &str = "phase-7.4-final-y-v1";
const OUTPUT: &str = "docs/results/phase7-4/final-y";
const COMMITMENTS: &str = "docs/results/phase7-4/held-out-sha256.json";
const PLAN: &str = "docs/phase-7.4-final-plan.md";
const BENCHMARK_PROTOCOL: &str = "docs/phase-7.4-benchmark.md";
const PREFLIGHT: &str = "docs/results/phase7-4/preflight.json";

#[derive(Deserialize)]
struct Slot {
    name: String,
    benchmark: Benchmark,
    id: String,
    address_sha256: String,
}

#[derive(Deserialize)]
struct Manifest {
    version: String,
    plan_sha256: String,
    benchmark_protocol_sha256: String,
    preflight_sha256: String,
    assessor_sha256: String,
    commitments_sha256: String,
    commitments: Value,
    rules: Value,
    slots: Vec<Slot>,
}

struct Finalist {
    slot: Slot,
    address: BabelAddress,
}

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn git_blob(freeze: &str, path: &str) -> Result<Vec<u8>> {
    let response = Command::new("git")
        .current_dir(repo())
        .args(["show", &format!("{freeze}:{path}")])
        .output()?;
    if !response.status.success() {
        return Err(format!("Freeze commit is missing {path}.").into());
    }
    Ok(response.stdout)
}

fn verify_deck(path: &Path, freeze: &str) -> Result<(Value, Vec<Finalist>, String)> {
    if freeze.len() != 40 || !freeze.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Supply the full freeze commit ID.".into());
    }
    let status = Command::new("git")
        .current_dir(repo())
        .args(["merge-base", "--is-ancestor", freeze, "HEAD"])
        .status()?;
    if !status.success() {
        return Err("The frozen manifest must be committed on the current history.".into());
    }
    let manifest = fs::read(path)?;
    if git_blob(freeze, &format!("{OUTPUT}/finalists.json"))? != manifest {
        return Err("The finalist manifest differs from the frozen Git blob.".into());
    }
    let digest = sha(&manifest);
    let deck: Manifest = serde_json::from_slice(&manifest)?;
    let official = git_blob(freeze, COMMITMENTS)?;
    if deck.version != VERSION
        || deck.plan_sha256 != sha(&git_blob(freeze, PLAN)?)
        || deck.benchmark_protocol_sha256 != sha(&git_blob(freeze, BENCHMARK_PROTOCOL)?)
        || deck.preflight_sha256 != sha(&git_blob(freeze, PREFLIGHT)?)
        || deck.assessor_sha256 != sha(&fs::read(std::env::current_exe()?)?)
        || deck.commitments_sha256 != sha(&official)
        || deck.commitments != serde_json::from_slice::<Value>(&official)?
        || deck.rules != serde_json::to_value(preflight::rules())?
        || deck.slots.len() != preflight::MODELS_PER_TASK * preflight::BENCHMARKS.len()
    {
        return Err(
            "Assessor, bank commitments, protocol, decision rules or deck differ from the freeze."
                .into(),
        );
    }
    let mut names = BTreeSet::new();
    let mut models = Vec::new();
    for slot in deck.slots {
        if slot.name.is_empty()
            || !slot
                .name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b))
            || !names.insert(slot.name.clone())
        {
            return Err("Invalid or duplicate finalist slot name.".into());
        }
        let bytes = git_blob(freeze, &format!("{OUTPUT}/finalists/{}.babel", slot.name))?;
        let address = BabelAddress::from_file(&bytes)?;
        if slot.address_sha256 != sha(&bytes) || slot.id != address.model_id() {
            return Err(format!(
                "Canonical address in {} differs from its manifest.",
                slot.name
            )
            .into());
        }
        models.push(Finalist { slot, address });
    }
    for benchmark in preflight::BENCHMARKS {
        if models
            .iter()
            .filter(|m| m.slot.benchmark == benchmark)
            .count()
            != preflight::MODELS_PER_TASK
        {
            return Err("The deck must allocate the preregistered slots to both tasks.".into());
        }
    }
    Ok((deck.commitments, models, digest))
}

#[cfg(unix)]
fn exposure(custody: &Path, work: &Path, freeze: &str, manifest: &str) -> Result<()> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let base = custody.canonicalize()?;
    if base.starts_with(repo().canonicalize()?)
        || fs::metadata(&base)?.permissions().mode() & 0o077 != 0
    {
        return Err("Use the existing owner-only custody directory outside the checkout.".into());
    }
    let path = base.join("experiment-y-exposure.json");
    let mut receipt = json!({
        "version":VERSION,"freeze_commit":freeze,"manifest_sha256":manifest,
        "first_access_unix_seconds":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
    });
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
    {
        Ok(mut file) => {
            serde_json::to_writer(&mut file, &receipt)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing: Value = serde_json::from_slice(&fs::read(&path)?)?;
            for key in ["version", "freeze_commit", "manifest_sha256"] {
                if receipt[key] != existing[key] {
                    return Err("This panel was exposed under a different frozen deck.".into());
                }
            }
            receipt = existing;
        }
        Err(e) => return Err(e.into()),
    }
    fs::write(work.join("exposure.json"), serde_json::to_vec(&receipt)?)?;
    Ok(())
}

#[cfg(not(unix))]
fn exposure(_: &Path, _: &Path, _: &str, _: &str) -> Result<()> {
    Err("Use the original owner-only Unix custody directory.".into())
}

struct VerifiedBank {
    benchmark: Benchmark,
    condition: Condition,
    commitment: String,
    bank: Bank,
}

fn open_banks(custody: &Path, expected: &Value) -> Result<Vec<VerifiedBank>> {
    let key: [u8; 32] = fs::read(custody.join("seed"))?
        .try_into()
        .map_err(|_| "Invalid sealed key length.")?;
    let mut opened = Vec::new();
    let mut entries = Vec::new();
    for benchmark in preflight::BENCHMARKS {
        for condition in Condition::HELD_OUT {
            let bank = Bank::held_out(benchmark, condition, &key);
            assert_eq!(bank.tags().len(), preflight::TAGS);
            assert_eq!(
                bank.tags()
                    .iter()
                    .map(|t| &t.id)
                    .collect::<BTreeSet<_>>()
                    .len(),
                preflight::TAGS
            );
            let mut hash = Sha256::new();
            serde_json::to_writer(&mut hash, &bank)?;
            let commitment = format!("{:x}", hash.finalize());
            entries.push(
                json!({"benchmark":benchmark,"condition":condition,"tags":bank.tags().len(),
                                "rows":bank.rows().count(),"sha256":commitment}),
            );
            opened.push(VerifiedBank {
                benchmark,
                condition,
                commitment,
                bank,
            });
        }
    }
    if json!({"dataset_version":DATASET,"format":"sha256-compact-serde-json-v1","banks":entries})
        != *expected
    {
        return Err("The regenerated held-out banks differ from the original commitments.".into());
    }
    Ok(opened)
}

fn score_bank(
    work: &Path,
    panel: &VerifiedBank,
    models: &[Finalist],
    deck_sha: &str,
) -> Result<()> {
    let task = serde_json::to_value(panel.benchmark)?;
    let condition = serde_json::to_value(panel.condition)?;
    let stem = format!("{}-{}", task.as_str().unwrap(), condition.as_str().unwrap());
    let output = work.join(format!("{stem}.json"));
    if output.is_file() {
        let prior: Value = serde_json::from_slice(&fs::read(&output)?)?;
        if prior["manifest_sha256"] == deck_sha && prior["bank_sha256"] == panel.commitment {
            return Ok(());
        }
        return Err("An assessment file belongs to a different freeze or bank.".into());
    }
    let mut evaluator = BankEvaluator::new(&panel.bank);
    let mut by_slot = Vec::new();
    let mut tested = BTreeMap::<&str, Value>::new();
    let mut actual = Work::default();
    let started = Instant::now();
    for final_model in models
        .iter()
        .filter(|m| m.slot.benchmark == panel.benchmark)
    {
        let id = final_model.slot.id.as_str();
        if !tested.contains_key(id) {
            let result = evaluator.evaluate(&final_model.address, false)?;
            let tags = &result.result.tag_primary;
            let lower = preflight::lower_bound(tags)?;
            let qualifies = preflight::qualifies(panel.benchmark, tags)?;
            actual += result.work;
            tested.insert(
                id,
                json!({"assessment":result,"lower_bound":lower,"qualifies":qualifies}),
            );
        }
        by_slot.push(json!({"slot":final_model.slot.name,"id":id}));
    }
    let mut file = fs::File::create(output.with_extension("writing"))?;
    serde_json::to_writer(
        &mut file,
        &json!({
            "benchmark":task,"condition":condition,"bank_sha256":panel.commitment,
            "manifest_sha256":deck_sha,"tags":panel.bank.tags().len(),"rows":panel.bank.rows().count(),
            "slots":by_slot,"unique":tested,"physical":actual,"active_seconds":started.elapsed().as_secs_f64(),
        }),
    )?;
    file.sync_all()?;
    fs::rename(output.with_extension("writing"), output)?;
    println!("Assessed {stem}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let [command, manifest, freeze] = args.as_slice()
        && command == "verify"
    {
        let (_, models, _) = verify_deck(
            Path::new(manifest),
            freeze.to_str().ok_or("Invalid freeze Git ID.")?,
        )?;
        println!(
            "Verified {} committed finalists and the assessor.",
            models.len()
        );
        return Ok(());
    }
    let [work, custody, manifest, freeze, workers] = args.as_slice() else {
        return Err("Use final_y_confirm WORK PRIVATE MANIFEST FREEZE_COMMIT WORKERS.".into());
    };
    let work = PathBuf::from(work);
    let custody = Path::new(custody);
    let freeze = freeze.to_str().ok_or("Invalid freeze Git ID.")?;
    let workers: usize = workers.to_str().ok_or("Invalid worker count.")?.parse()?;
    if !(1..=10).contains(&workers) {
        return Err("Choose one to ten trial workers.".into());
    }
    let (commitments, models, digest) = verify_deck(Path::new(manifest), freeze)?;
    fs::create_dir_all(work.join("heldout"))?;
    exposure(custody, &work, freeze, &digest)?;
    let banks = open_banks(custody, &commitments)?;
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some(panel) = banks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        score_bank(&work.join("heldout"), panel, &models, &digest)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle.join().map_err(|_| "Held-out worker panicked.")??;
        }
        Ok(())
    })
}
