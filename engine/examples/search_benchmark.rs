//! Compare incremental search against a straightforward full-inference loop.

use std::time::Instant;

use mind_engine::search::{SearchConfig, SearchMode, SearchSession, SearchStatus, SearchStrategy};
use mind_engine::{CONTEXT_LENGTH, Mind, create_model};
use serde::Serialize;

#[derive(Serialize)]
struct Row {
    address: String,
    weight_hash: String,
    generated_bytes: Vec<u8>,
}

#[derive(Serialize)]
struct Summary {
    exact_matches: u32,
    results: Vec<Row>,
}

fn sample(text: &str, size: usize) -> String {
    text.chars().cycle().take(size).collect()
}

fn full_context_score(mind: &Mind, prompt: &str, target: &[u8]) -> f64 {
    let mut context: Vec<_> = prompt.bytes().collect();
    let mut score = 0.0;
    if context.is_empty() {
        context.push(0);
    }
    for &byte in target {
        let window = &context[context.len().saturating_sub(CONTEXT_LENGTH)..];
        let logits = mind
            .forward(window)
            .expect("benchmark uses a nonempty window");
        let last = &logits[logits.len() - 1];
        let max = f64::from(last.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let denominator: f64 = last
            .iter()
            .map(|&item| libm::exp(f64::from(item) - max))
            .sum();
        score += (f64::from(last[usize::from(byte)]) - max) - libm::log(denominator);
        context.push(byte);
    }
    score
}

fn full_inference(config: &SearchConfig) -> Summary {
    let mut ranked = Vec::<(f64, Row)>::new();
    let mut exact_matches = 0;
    let cap = config.max_results as usize;
    for position in 1..=config.budget {
        let address = config
            .strategy
            .address_at(position)
            .expect("benchmark addresses fit");
        let model = create_model(address);
        let bytes = model.generate_text(&config.prompt, config.target.len(), false);
        let exact = bytes == config.target.as_bytes();
        exact_matches += u32::from(exact);
        let score = match config.mode {
            SearchMode::Exact if !exact => continue,
            SearchMode::Exact => 0.0,
            SearchMode::Probability => {
                full_context_score(&model, &config.prompt, config.target.as_bytes())
            }
        };
        if ranked.len() == cap && ranked.last().is_some_and(|(last, _)| score <= *last) {
            continue;
        }
        ranked.push((
            score,
            Row {
                address: address.to_string(),
                weight_hash: model.hash_weights().to_owned(),
                generated_bytes: bytes,
            },
        ));
        ranked.sort_by(|first, second| second.0.total_cmp(&first.0));
        ranked.truncate(cap);
    }
    Summary {
        exact_matches,
        results: ranked.into_iter().map(|(_, row)| row).collect(),
    }
}

fn incremental(config: SearchConfig) -> Result<Summary, Box<dyn std::error::Error>> {
    let mut session = SearchSession::new(config)?;
    let clock = Instant::now();
    while session.progress().status == SearchStatus::Running {
        session.step(16, || clock.elapsed().as_secs_f64() * 1_000.0);
    }
    Ok(Summary {
        exact_matches: session.progress().exact_matches,
        results: session
            .results()
            .iter()
            .map(|result| Row {
                address: result.address.clone(),
                weight_hash: result.weight_hash.clone(),
                generated_bytes: result.generated_bytes.clone(),
            })
            .collect(),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [algorithm, mode_name, count, prompt_bytes, target_bytes] = args.as_slice() else {
        return Err("Usage: search_benchmark incremental|baseline exact|probability MODELS PROMPT_BYTES TARGET_BYTES".into());
    };
    let mode = match mode_name.as_str() {
        "exact" => SearchMode::Exact,
        "probability" => SearchMode::Probability,
        _ => return Err("Invalid evaluation mode.".into()),
    };
    let count = count.parse::<u32>()?;
    let prompt_bytes = prompt_bytes.parse::<usize>()?;
    let target_bytes = target_bytes.parse::<usize>()?;
    let config = SearchConfig {
        prompt: sample(
            "What is 2+2? In the library of minds, the next answer is ",
            prompt_bytes,
        ),
        target: sample("4 this is the expected answer", target_bytes),
        strategy: SearchStrategy::Sequential { start: 0 },
        mode,
        budget: count,
        max_results: 3,
    };
    let started = Instant::now();
    let summary = match algorithm.as_str() {
        "incremental" => incremental(config)?,
        "baseline" => full_inference(&config),
        _ => return Err("Invalid benchmark implementation.".into()),
    };
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({
            "algorithm": algorithm, "mode": mode_name, "count": count,
            "prompt_bytes": prompt_bytes, "target_bytes": target_bytes,
            "seconds": seconds, "models_per_second": f64::from(count) / seconds, "summary": summary,
        })
    );
    Ok(())
}
