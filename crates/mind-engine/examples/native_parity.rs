//! Emit native results for a bit-for-bit comparison with the WebAssembly build.

use mind_engine::{create_model, parse_address};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    address: String,
    generations: Vec<Generation>,
    forward: Vec<Forward>,
}

#[derive(Deserialize)]
struct Generation {
    prompt: String,
    count: usize,
    valid_utf8: bool,
}

#[derive(Deserialize)]
struct Forward {
    tokens: Vec<u8>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = include_str!("../../../tests/fixtures/python-reference.json");
    let reference: Reference = serde_json::from_str(source)?;
    let mut results = Vec::new();
    for case in reference.cases {
        let mind = create_model(parse_address(&case.address)?);
        let generations: Vec<_> = case
            .generations
            .iter()
            .map(|run| mind.generate_text(&run.prompt, run.count, run.valid_utf8))
            .collect();
        let mut logits = Vec::new();
        for input in case.forward {
            let mut digest = Sha256::new();
            for value in mind.forward(&input.tokens)?.into_iter().flatten() {
                digest.update(value.to_le_bytes());
            }
            logits.push(format!("{:x}", digest.finalize()));
        }
        results.push(json!({"address": case.address, "hash": mind.hash_weights(), "generations": generations, "logits": logits}));
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
