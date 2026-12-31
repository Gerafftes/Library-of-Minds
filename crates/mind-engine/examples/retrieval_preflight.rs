//! Produce the public preflight report and commit to embargoed held-out banks.

use mind_engine::benchmark::retrieval::{Bank, Condition, VERSION, preflight};
use mind_engine::guided::frozen_core::Benchmark;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Serialize)]
struct Commitment {
    benchmark: Benchmark,
    condition: Condition,
    tags: usize,
    rows: usize,
    sha256: String,
}

#[derive(Serialize)]
struct Seal {
    dataset_version: &'static str,
    format: &'static str,
    banks: Vec<Commitment>,
}

fn commitments(key: &[u8; 32]) -> Result<Vec<u8>> {
    let mut banks = Vec::new();
    for benchmark in preflight::BENCHMARKS {
        for condition in Condition::HELD_OUT {
            let bank = Bank::held_out(benchmark, condition, key);
            let tags: BTreeSet<_> = bank.tags().iter().map(|tag| &tag.id).collect();
            if tags.len() != preflight::TAGS {
                return Err(
                    "A held-out bank does not have the planned number of distinct tags.".into(),
                );
            }
            let mut hash = Sha256::new();
            serde_json::to_writer(&mut hash, &bank)?;
            banks.push(Commitment {
                benchmark,
                condition,
                tags: tags.len(),
                rows: bank.rows().count(),
                sha256: format!("{:x}", hash.finalize()),
            });
        }
    }
    document(&Seal {
        dataset_version: VERSION,
        format: "sha256-compact-serde-json-v1",
        banks,
    })
}

fn document<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg(unix)]
fn create_key(directory: &Path) -> Result<[u8; 32]> {
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};

    let mut key = [0; 32];
    getrandom::fill(&mut key).map_err(|error| error.to_string())?;
    fs::DirBuilder::new().mode(0o700).create(directory)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(directory.join("seed"))?;
    file.write_all(&key)?;
    file.sync_all()?;
    Ok(key)
}

#[cfg(not(unix))]
fn create_key(_: &Path) -> Result<[u8; 32]> {
    Err("Create the embargo key on a Unix host with owner-only permissions.".into())
}

fn outside_checkout(path: &Path) -> Result<()> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .canonicalize()?;
    let location = if path.exists() {
        path.canonicalize()?
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?
    };
    if location.starts_with(repo) {
        return Err("Keep the embargo key outside the checkout.".into());
    }
    Ok(())
}

fn reserved_commitments(directory: &Path) -> Result<Vec<u8>> {
    outside_checkout(directory)?;
    let key: [u8; 32] = fs::read(directory.join("seed"))?
        .try_into()
        .map_err(|_| "The embargo key must contain exactly 32 bytes.")?;
    commitments(&key)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [command] if command == "preflight" => {
            io::stdout().write_all(&document(&preflight::run()?)?)?;
        }
        [command, private] if command == "seal" => {
            let directory = Path::new(private);
            outside_checkout(directory)?;
            let key = create_key(directory)?;
            io::stdout().write_all(&commitments(&key)?)?;
        }
        [command, private] if command == "commitments" => {
            io::stdout().write_all(&reserved_commitments(Path::new(private))?)?;
        }
        [command, private, manifest] if command == "verify-seal" => {
            if reserved_commitments(Path::new(private))? != fs::read(manifest)? {
                return Err("Held-out bank commitments differ from the manifest.".into());
            }
            println!("Verified all held-out commitments without opening an assessment.");
        }
        _ => return Err("Usage: retrieval_preflight preflight | seal PRIVATE_DIRECTORY | commitments PRIVATE_DIRECTORY | verify-seal PRIVATE_DIRECTORY MANIFEST".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_directories_inside_checkout() {
        let docs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
        assert!(docs.is_dir());
        assert!(outside_checkout(&docs).is_err());
    }
}
