//! Measure operations and matched v1/Q8 search workloads without browser overhead.

use std::hint::black_box;
use std::time::Instant;

use mind_engine::babel::{BabelAddress, BabelMind};
use mind_engine::search::{
    BabelSearchConfig, BabelSearchStrategy, SearchConfig, SearchMode, SearchSession, SearchStatus,
    SearchStrategy,
};
use mind_engine::{create_model, export_model, import_model};
use serde_json::json;

fn microseconds<T>(samples: u32, mut operation: impl FnMut(u32) -> T) -> f64 {
    black_box(operation(0));
    let started = Instant::now();
    for index in 0..samples {
        black_box(operation(index));
    }
    started.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(samples)
}

fn micro(samples: u32) -> Result<(), Box<dyn std::error::Error>> {
    if samples == 0 {
        return Err("Samples must be positive".into());
    }
    let original = create_model(226);
    let converted = BabelMind::convert_v1(&original);
    let address = BabelAddress::seeded(0, 0);
    let raw = address.as_bytes();
    let file = address.to_file();
    let checkpoint = export_model(&original)?;
    let prompt = "What is 2 + 2?";
    let token_count = 32;
    let v1_inference = microseconds(samples, |_| {
        original.generate_text(prompt, token_count, false)
    });
    let babel_inference = microseconds(samples, |_| {
        converted.generate_text(prompt, token_count, false)
    });
    println!(
        "{}",
        json!({
            "samples": samples,
            "v1_model_us": microseconds(samples, |i| create_model(u64::from(i))),
            "seeded_address_us": microseconds(samples, |i| BabelAddress::seeded(0, i)),
            "full_random_address_us": microseconds(samples, |_| BabelAddress::random().unwrap()),
            "decode_us": microseconds(samples, |_| BabelMind::new(BabelAddress::from_bytes(raw).unwrap())),
            "export_file_us": microseconds(samples, |_| address.to_file()),
            "import_file_us": microseconds(samples, |_| BabelAddress::from_file(&file).unwrap()),
            "import_model_us": microseconds(samples, |_| BabelMind::new(BabelAddress::from_file(&file).unwrap())),
            "v1_checkpoint_bytes": checkpoint.len(),
            "v1_export_us": microseconds(samples, |_| export_model(&original).unwrap()),
            "v1_import_us": microseconds(samples, |_| import_model(&checkpoint).unwrap()),
            "v1_bytes_per_second": (token_count as f64) * 1_000_000.0 / v1_inference,
            "q8_bytes_per_second": (token_count as f64) * 1_000_000.0 / babel_inference,
            "conversion": converted.metadata().conversion,
            "comparison": converted.compare_v1(prompt, token_count),
        })
    );
    Ok(())
}

fn search(space: &str, mode_name: &str, budget: u32) -> Result<(), Box<dyn std::error::Error>> {
    let mode = match mode_name {
        "exact" => SearchMode::Exact,
        "probability" => SearchMode::Probability,
        _ => return Err("Unknown evaluation mode".into()),
    };
    let prompt = "What is 2 + 2?".into();
    let target = "4".into();
    let mut session = match space {
        "v1" => SearchSession::new(SearchConfig {
            prompt,
            target,
            strategy: SearchStrategy::Random { seed: 0 },
            mode,
            budget,
            max_results: 3,
        })?,
        "q8" => SearchSession::new_babel(BabelSearchConfig {
            prompt,
            target,
            strategy: BabelSearchStrategy::Random { seed: 0 },
            mode,
            budget,
            max_results: 3,
        })?,
        _ => return Err("Unknown model space".into()),
    };
    let started = Instant::now();
    while session.progress().status == SearchStatus::Running {
        session.step(16, || started.elapsed().as_secs_f64() * 1000.0);
    }
    let seconds = started.elapsed().as_secs_f64();
    let progress = session.progress();
    println!(
        "{}",
        json!({
            "space": space, "mode": mode_name, "budget": budget, "checked": progress.checked,
            "seconds": seconds, "models_per_second": f64::from(progress.checked) / seconds,
            "exact_matches": progress.exact_matches,
            "first_ids": session.results().iter().map(|result| &result.address).collect::<Vec<_>>(),
        })
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, samples] if command == "micro" => micro(samples.parse()?),
        [command, space, mode, budget] if command == "search" => {
            search(space, mode, budget.parse()?)
        }
        _ => Err("Usage: babel_bench micro SAMPLES | search v1|q8 exact|probability MODELS".into()),
    }
}
