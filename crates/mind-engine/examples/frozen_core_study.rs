//! Score Phase 7.1 byte tasks with the native engine and its canonical codec.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use mind_engine::babel::{self, BabelAddress, BabelMind, decode_address, encode_weights};
use mind_engine::guided::reference::{NoCoreControl, Provenance, Reference};
use mind_engine::{CONTEXT_LENGTH, ContextError, VOCAB_SIZE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

type Logits = [f32; VOCAB_SIZE];

#[derive(Deserialize)]
struct Row {
    prompt: String,
    target: u8,
    first_value: Option<u8>,
}

#[derive(Deserialize)]
struct Bank {
    alphabet: String,
    paired: bool,
    rows: Vec<Row>,
}

impl Bank {
    fn validate(&self) -> Result<(), &'static str> {
        let alphabet = self.alphabet.as_bytes();
        if alphabet.len() != 4
            || !alphabet.windows(2).all(|p| p[0] < p[1])
            || self.rows.is_empty()
            || self.rows.iter().any(|row| {
                row.prompt.is_empty()
                    || row.prompt.len() > CONTEXT_LENGTH
                    || !row.prompt.is_ascii()
                    || !alphabet.contains(&row.target)
            })
        {
            return Err("Invalid byte task bank.");
        }
        if self.paired
            && (!self.rows.len().is_multiple_of(2)
                || !self.rows.chunks_exact(2).all(|pair| {
                    let [a, b] = pair else { unreachable!() };
                    let pa = a.prompt.as_bytes();
                    let pb = b.prompt.as_bytes();
                    pa.len() == pb.len()
                        && pa.len() >= 3
                        && pa[..pa.len() - 2] == pb[..pb.len() - 2]
                        && pa[pa.len() - 2] == b'a'
                        && pb[pb.len() - 2] == b'b'
                        && pa.last() == pb.last()
                        && a.target != b.target
                        && a.first_value == b.first_value
                        && [Some(a.target), Some(b.target)].contains(&a.first_value)
                }))
        {
            return Err("Invalid counterfactual query pairs.");
        }
        Ok(())
    }
}

enum Fp32 {
    Standard(Reference),
    Bypass(NoCoreControl),
}

impl Fp32 {
    fn provenance(&self) -> &Provenance {
        match self {
            Self::Standard(model) => &model.provenance,
            Self::Bypass(model) => model.provenance(),
        }
    }

    fn next_logits(&self, tokens: &[u8]) -> Result<Logits, ContextError> {
        match self {
            Self::Standard(model) => Ok(*model.forward(tokens)?.last().unwrap()),
            Self::Bypass(model) => model.next_logits(tokens),
        }
    }
}

fn argmax(logits: &Logits, bytes: impl IntoIterator<Item = u8>) -> u8 {
    let mut bytes = bytes.into_iter();
    let mut best = bytes.next().unwrap();
    for byte in bytes {
        if logits[usize::from(byte)] > logits[usize::from(best)] {
            best = byte;
        }
    }
    best
}

#[derive(Serialize)]
struct Pairs {
    count: usize,
    both_correct: usize,
    same_prediction: usize,
    first_value: usize,
}

#[derive(Serialize)]
struct Assessment {
    rows: usize,
    exact: usize,
    in_alphabet: usize,
    restricted_exact: usize,
    mean_alphabet_mass: f64,
    pairs: Option<Pairs>,
    inference_seconds: f64,
    predictions: Vec<u8>,
}

fn score(bank: &Bank, logits: &[Logits], inference_seconds: f64) -> Assessment {
    let alphabet = bank.alphabet.as_bytes();
    let mut exact = 0;
    let mut in_alphabet = 0;
    let mut restricted_exact = 0;
    let mut alphabet_mass = 0.0;
    let mut predictions = Vec::with_capacity(logits.len());
    for (row, logits) in bank.rows.iter().zip(logits) {
        let prediction = argmax(logits, 0..=u8::MAX);
        predictions.push(prediction);
        exact += usize::from(prediction == row.target);
        in_alphabet += usize::from(alphabet.contains(&prediction));
        restricted_exact += usize::from(argmax(logits, alphabet.iter().copied()) == row.target);
        let max = f64::from(logits[usize::from(prediction)]);
        let weights = logits.map(|v| (f64::from(v) - max).exp());
        let sum: f64 = weights.iter().sum();
        alphabet_mass += alphabet
            .iter()
            .map(|&i| weights[usize::from(i)])
            .sum::<f64>()
            / sum;
    }
    let pairs = bank.paired.then(|| {
        let mut result = Pairs {
            count: logits.len() / 2,
            both_correct: 0,
            same_prediction: 0,
            first_value: 0,
        };
        for (pair, output) in bank.rows.chunks_exact(2).zip(predictions.chunks_exact(2)) {
            result.both_correct +=
                usize::from(pair[0].target == output[0] && pair[1].target == output[1]);
            result.same_prediction += usize::from(output[0] == output[1]);
            result.first_value += pair
                .iter()
                .zip(output)
                .filter(|(row, byte)| row.first_value == Some(**byte))
                .count();
        }
        result
    });
    Assessment {
        rows: logits.len(),
        exact,
        in_alphabet,
        restricted_exact,
        mean_alphabet_mass: alphabet_mass / logits.len() as f64,
        pairs,
        inference_seconds,
        predictions,
    }
}

fn assess(
    bank: &Bank,
    path: &Path,
    forward: impl Fn(&[u8]) -> Result<Logits, ContextError>,
) -> Result<(Assessment, Vec<Logits>), Box<dyn Error>> {
    let start = Instant::now();
    let logits = bank
        .rows
        .iter()
        .map(|row| forward(row.prompt.as_bytes()))
        .collect::<Result<Vec<_>, _>>()?;
    let seconds = start.elapsed().as_secs_f64();
    let mut stream = BufWriter::new(File::create_new(path)?);
    for row in &logits {
        if row.iter().any(|v| !v.is_finite()) {
            return Err("Non-finite model logits.".into());
        }
        for value in row {
            stream.write_all(&value.to_le_bytes())?;
        }
    }
    stream.flush()?;
    Ok((score(bank, &logits, seconds), logits))
}

fn compare(fp32: &(Assessment, Vec<Logits>), q8: &(Assessment, Vec<Logits>)) -> Value {
    let mut absolute = 0.0;
    let mut squared = 0.0;
    let mut maximum = 0.0_f64;
    for (&left, &right) in fp32.1.iter().flatten().zip(q8.1.iter().flatten()) {
        let delta = (f64::from(left) - f64::from(right)).abs();
        absolute += delta;
        squared += delta * delta;
        maximum = maximum.max(delta);
    }
    let count = (fp32.0.rows * VOCAB_SIZE) as f64;
    json!({
        "greedy_agreement": fp32.0.predictions.iter().zip(&q8.0.predictions).filter(|(a, b)| a == b).count(),
        "logit_mae": absolute / count,
        "logit_rmse": (squared / count).sqrt(),
        "logit_max_abs_error": maximum,
    })
}

fn quantize(
    reference: &Reference,
    run: &Path,
    arm: &str,
) -> Result<(BabelMind, Value), Box<dyn Error>> {
    let (address, tensors) = reference.q8_with_tensor_statistics();
    let file = address.to_file();
    let reloaded = BabelAddress::from_file(&file)?;
    if encode_weights(&decode_address(&reloaded)) != address || reloaded.to_file() != file {
        return Err("Canonical Q8 round-trip failed.".into());
    }
    if arm == "quantized_core" {
        let seed_file = fs::read(run.join("../untrained/model.babel"))?;
        let seed = BabelAddress::from_file(&seed_file)?;
        for t in tensors.iter().filter(|t| t.name.starts_with("blocks.")) {
            let range = t.offset..t.offset + t.elements;
            if address.as_bytes()[range.clone()] != seed.as_bytes()[range] {
                return Err(format!("Quantized frozen tensor changed: {}.", t.name).into());
            }
        }
    }
    let file_path = run.join("model.babel");
    if file_path.exists() {
        if fs::read(file_path)? != file {
            return Err("Existing .babel address disagrees with canonical conversion.".into());
        }
    } else {
        fs::write(file_path, file)?;
    }
    let mind = BabelMind::new(reloaded);
    let audit = json!({
        "format": babel::ADDRESS_VERSION, "address_bytes": babel::ADDRESS_BYTES,
        "model_id": mind.model_id(), "decoded_weight_hash": mind.hash_weights(),
        "address_file": "model.babel", "saturated": tensors.iter().map(|t| t.saturated).sum::<usize>(),
        "tensors": tensors,
    });
    Ok((mind, audit))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [arm, run, datasets, phase, banks @ ..] = args.as_slice() else {
        return Err("Pass a variant, run directory, dataset, phase and bank names.".into());
    };
    if !matches!(phase.as_str(), "validation" | "assessment")
        || banks.is_empty()
        || banks
            .iter()
            .any(|bank| !bank.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'))
    {
        return Err("Use validation or assessment with valid bank names.".into());
    }
    let run = Path::new(run);
    let datasets: BTreeMap<String, Bank> = serde_json::from_slice(&fs::read(datasets)?)?;
    for name in banks {
        datasets
            .get(name)
            .ok_or("Unknown dataset bank.")?
            .validate()?;
    }
    let checkpoint = fs::read(run.join("model.safetensors"))?;
    let fp32 = if arm == "no_core" {
        Fp32::Bypass(NoCoreControl::from_safetensors(&checkpoint)?)
    } else {
        Fp32::Standard(Reference::from_safetensors(&checkpoint)?)
    };
    let (q8, audit) = match &fp32 {
        Fp32::Standard(reference) => {
            let (q8, audit) = quantize(reference, run, arm)?;
            (Some(q8), audit)
        }
        Fp32::Bypass(_) => (None, Value::Null),
    };
    let output = run.join(phase);
    fs::create_dir(&output)?;
    let mut results = BTreeMap::new();
    for name in banks {
        let bank = &datasets[name];
        let fp = assess(bank, &output.join(format!("{name}.fp32.f32le")), |p| {
            fp32.next_logits(p)
        })?;
        let row = if let Some(q8) = &q8 {
            let quantized = assess(bank, &output.join(format!("{name}.q8.f32le")), |p| {
                Ok(*q8.forward(p)?.last().unwrap())
            })?;
            json!({"fp32": fp.0, "q8": quantized.0, "comparison": compare(&fp, &quantized)})
        } else {
            json!({"fp32": fp.0, "q8": null, "comparison": null})
        };
        results.insert(name, row);
    }
    let report = json!({"provenance": fp32.provenance(), "q8": audit, "banks": results});
    let mut file = BufWriter::new(File::create_new(output.join("report.json"))?);
    serde_json::to_writer(&mut file, &report)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_value_shortcut_gets_half_exact_and_zero_pairs() {
        let bank: Bank = serde_json::from_value(json!({
            "alphabet": "ABCD", "paired": true, "rows": [
                {"prompt": "r2000|aAbB?a=", "target": 65, "first_value": 65},
                {"prompt": "r2000|aAbB?b=", "target": 66, "first_value": 65}
            ]
        }))
        .unwrap();
        bank.validate().unwrap();
        let mut logits = [0.0; VOCAB_SIZE];
        logits[65] = 2.0;
        let result = score(&bank, &[logits, logits], 0.0);
        let pairs = result.pairs.unwrap();
        assert_eq!(
            (
                result.exact,
                pairs.both_correct,
                pairs.same_prediction,
                pairs.first_value
            ),
            (1, 0, 1, 2)
        );
        let mut switched = logits;
        switched[66] = 3.0;
        let result = score(&bank, &[logits, switched], 0.0);
        assert_eq!((result.exact, result.pairs.unwrap().both_correct), (2, 1));
    }
}
