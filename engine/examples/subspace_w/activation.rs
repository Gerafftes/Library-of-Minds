use super::{Result, VERSION, discovery, read_address, validation};
use mind_engine::babel::BabelMind;
use mind_engine::benchmark::retrieval::{Bank, Row};
use mind_engine::diagnostic::{HiddenStateExplorer, TAPS};
use mind_engine::{EMBEDDING_DIM, VOCAB_SIZE};
use serde_json::json;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

const VALIDATION_SEED: u64 = 74_940;
const POSITION_SEED: u64 = 74_941;
const POSITION_ROWS: usize = 128;

fn position_probe() -> Bank {
    Bank::character_position_probe(POSITION_SEED)
}

fn greedy(logits: &[f32; VOCAB_SIZE]) -> u8 {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u8
}

pub(super) fn banks() -> Result<()> {
    let discovery = discovery();
    let validation = validation(VALIDATION_SEED)?;
    let probe = position_probe();
    let collect = |bank: &Bank| bank.rows().map(|r| json!(r)).collect::<Vec<_>>();
    println!(
        "{}",
        json!({
            "version": VERSION, "taps": TAPS, "discovery": collect(&discovery),
            "validation": collect(&validation),
            "position": probe.rows().take(POSITION_ROWS).collect::<Vec<&Row>>(),
            "validation_seed": VALIDATION_SEED, "position_seed": POSITION_SEED,
        })
    );
    Ok(())
}

pub(super) fn trace(path: &Path, output: &Path) -> Result<()> {
    let address = read_address(path)?;
    let mind = BabelMind::new(address);
    let mut explorer = HiddenStateExplorer::from_q8(&mind);
    let discovery = discovery();
    let validation = validation(VALIDATION_SEED)?;
    let probe = position_probe();
    let mut file = BufWriter::new(File::create(output)?);
    let mut predictions = Vec::new();
    let mut checked_logits = 0;
    for (i, row) in discovery
        .rows()
        .chain(validation.rows())
        .chain(probe.rows().take(POSITION_ROWS))
        .enumerate()
    {
        let tokens = row.prompt.as_bytes();
        let states = explorer.trace(tokens)?;
        let normal = mind.forward(tokens)?;
        let last = states.len() - 1;
        // Check all answer logits and sample full traces.
        let first = if i % 64 == 0 { 0 } else { last };
        for j in first..=last {
            let logits = explorer.head_logits(&states[j][TAPS.len() - 1]);
            if logits.map(f32::to_bits) != normal[j].map(f32::to_bits) {
                return Err("Hidden-state head logits differ from standard inference.".into());
            }
            checked_logits += VOCAB_SIZE;
        }
        for value in states[last].iter().flatten() {
            file.write_all(&value.to_le_bytes())?;
        }
        predictions.push(greedy(&normal[last]));
    }
    file.flush()?;
    println!(
        "{}",
        json!({"model_id":mind.model_id(), "checked_logit_values":checked_logits, "predictions":predictions})
    );
    Ok(())
}

pub(super) fn readout(path: &Path) -> Result<()> {
    let mind = BabelMind::new(read_address(path)?);
    let explorer = HiddenStateExplorer::from_q8(&mind);
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes)?;
    let rows = bytes.chunks_exact(4 * EMBEDDING_DIM);
    if !rows.remainder().is_empty() {
        return Err("Each pre-head vector requires 64 little-endian FP32 values.".into());
    }
    let mut predictions = Vec::with_capacity(rows.len());
    for row in rows {
        let hidden =
            std::array::from_fn(|i| f32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap()));
        if hidden.iter().any(|x| !x.is_finite()) {
            return Err("Invalid non-finite pre-head value.".into());
        }
        predictions.push(greedy(&explorer.head_logits(&hidden)));
    }
    io::stdout().write_all(&predictions)?;
    Ok(())
}
