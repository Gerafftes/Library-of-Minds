//! Public activation diagnostics and budget-matched affine Q8 search for Experiment W.

use mind_engine::babel::BabelAddress;
use mind_engine::benchmark::retrieval::{Bank, preflight::DISCOVERY_SEED};
use mind_engine::guided::frozen_core::Benchmark;
use std::fs;
use std::path::Path;

#[path = "subspace_w/activation.rs"]
mod activation;
#[path = "subspace_w/parameters.rs"]
mod parameters;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const VERSION: &str = "phase-7.4-subspace-w-v1";

fn discovery() -> Bank {
    Bank::discovery(Benchmark::Character, DISCOVERY_SEED)
}

fn validation(seed: u64) -> Result<Bank> {
    Ok(Bank::validation_prefix(Benchmark::Character, seed, 128)?)
}

fn read_address(path: &Path) -> Result<BabelAddress> {
    Ok(BabelAddress::from_file(&fs::read(path)?)?)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command] if command == "banks" => activation::banks(),
        [command, address, output] if command == "trace" => {
            activation::trace(Path::new(address), Path::new(output))
        }
        [command, address] if command == "readout" => activation::readout(Path::new(address)),
        [command, work, workers, rest @ ..] if command == "search" || command == "validate" => {
            let worker_count = workers.parse()?;
            let seeds = match rest {
                [] => &parameters::SEEDS[..],
                [seed] => std::slice::from_ref(
                    parameters::SEEDS
                        .iter()
                        .find(|&&n| seed.parse::<u64>() == Ok(n))
                        .ok_or("Choose one of the six frozen initialization seeds.")?,
                ),
                _ => return Err("Supply at most one initialization seed.".into()),
            };
            if command == "search" {
                parameters::run(Path::new(work), worker_count, seeds)
            } else {
                parameters::validate(Path::new(work), worker_count, seeds)
            }
        }
        _ => Err("Use banks, trace MODEL OUT, readout MODEL, search WORK WORKERS [SEED], or validate WORK WORKERS [SEED].".into()),
    }
}
