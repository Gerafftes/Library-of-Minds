//! Budget-matched untrained search and sealed generalization for Experiment Y.

use mind_engine::guided::frozen_core::Benchmark;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "final_y/search.rs"]
mod search;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const VERSION: &str = "phase-7.4-final-y-v1";

fn name(task: Benchmark) -> &'static str {
    match task {
        Benchmark::Character => "character",
        Benchmark::Retrieval => "retrieval",
    }
}

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn save_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let staging = path.with_extension("writing");
    fs::write(&staging, serde_json::to_vec(value)?)?;
    fs::rename(staging, path)?;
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
                    while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                        f(item)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "Experiment Y worker panicked.")??;
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [cmd, root, workers] if cmd == "pilot" || cmd == "run" || cmd == "validate" => {
            let work = Path::new(root);
            let workers = workers.to_str().ok_or("Invalid worker count.")?.parse()?;
            if cmd == "validate" {
                search::validate(work, workers)
            } else {
                search::run(work, workers, cmd == "pilot")
            }
        }
        _ => Err("Use final_y pilot|run|validate WORK WORKERS.".into()),
    }
}
