//! Development banks, paired reference checks and canonical conversion.

use mind_engine::babel::{BabelAddress, BabelMind, decode_address, encode_weights};
use mind_engine::behavior::final_eval::BankEvaluator;
use mind_engine::benchmark::retrieval::{Bank, preflight};
use mind_engine::guided::frozen_core::Benchmark;
use mind_engine::guided::reference::Reference;
use serde_json::json;
use std::{error::Error, fs, io, io::Read, path::Path};

const TRAINING_SEED: u64 = 74_001;

fn bank(name: &str) -> Result<Bank, Box<dyn Error>> {
    Ok(match name {
        "training" => Bank::reference_training(Benchmark::Retrieval, TRAINING_SEED),
        "discovery" => Bank::discovery(Benchmark::Retrieval, preflight::DISCOVERY_SEED),
        "validation" => Bank::validation(Benchmark::Retrieval, preflight::VALIDATION_SEED),
        "fresh-character" => Bank::validation(Benchmark::Character, 75_201),
        "fresh-retrieval" => Bank::validation(Benchmark::Retrieval, 75_202),
        _ => return Err("Unknown reference bank.".into()),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let out = io::stdout().lock();
    match args.as_slice() {
        [command, split] if command == "bank" => {
            serde_json::to_writer(out, &bank(split)?)?;
        }
        [command, split, source] if command == "score" => {
            let bank = bank(split)?;
            let predictions = if source == "oracle" {
                preflight::control_predictions(&bank, preflight::Control::Oracle, 0)?
            } else if source == "fixed-position" && split == "fresh-retrieval" {
                preflight::control_predictions(&bank, preflight::Control::FixedPosition, 0)?
            } else if source == "-" {
                let mut bytes = Vec::new();
                io::stdin()
                    .take(bank.rows().count() as u64 + 1)
                    .read_to_end(&mut bytes)?;
                bytes
            } else {
                fs::read(source)?
            };
            serde_json::to_writer(out, &bank.score_predictions(predictions)?)?;
        }
        [command, split, file] if command == "check-q8" => {
            let bank = bank(split)?;
            let address = BabelAddress::from_file(&fs::read(file)?)?;
            let measured = BankEvaluator::new(&bank).evaluate(&address, false)?;
            serde_json::to_writer(out, &measured.result)?;
        }
        [command, checkpoint, output] if command == "quantize" => {
            let reference = Reference::from_safetensors(&fs::read(checkpoint)?)?;
            let (address, tensors) = reference.q8_with_tensor_statistics();
            let file = address.to_file();
            let restored = BabelAddress::from_file(&file)?;
            if restored != address || encode_weights(&decode_address(&restored)) != address {
                return Err("Canonical Q8 round-trip failed.".into());
            }
            if Path::new(output).exists() {
                if fs::read(output)? != file {
                    return Err("Existing .babel address differs from canonical conversion.".into());
                }
            } else {
                fs::write(output, file)?;
            }
            serde_json::to_writer(
                out,
                &json!({
                    "provenance": reference.provenance,
                    "format": mind_engine::babel::ADDRESS_VERSION,
                    "model_id": address.model_id(),
                    "decoded_weight_hash": BabelMind::new(restored).hash_weights(),
                    "saturated": tensors.iter().map(|tensor| tensor.saturated).sum::<usize>(),
                    "tensors": tensors,
                }),
            )?;
        }
        _ => {
            return Err(
                "Use bank SPLIT, score SPLIT PREDICTIONS, check-q8 SPLIT ADDRESS or quantize CHECKPOINT ADDRESS.".into(),
            );
        }
    }
    Ok(())
}
