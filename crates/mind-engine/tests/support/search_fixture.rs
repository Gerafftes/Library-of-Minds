use mind_engine::parse_address;
use mind_engine::search::{SearchConfig, SearchMode, SearchStrategy};
use serde::Deserialize;
use serde_json::Value;

pub(crate) const REFERENCE: &str = include_str!("../../../../tests/fixtures/search-reference.json");

#[derive(Deserialize)]
pub(crate) struct FixtureConfig {
    prompt: String,
    target: String,
    strategy: String,
    address: String,
    mode: String,
    budget: u32,
    max_results: u32,
}

pub(crate) fn config(value: &Value) -> SearchConfig {
    let input: FixtureConfig = serde_json::from_value(value.clone()).expect("valid search fixture");
    let address = parse_address(&input.address).expect("valid address in search fixture");
    let strategy = match input.strategy.as_str() {
        "random" => SearchStrategy::Random { seed: address },
        "sequential" => SearchStrategy::Sequential { start: address },
        other => panic!("unknown fixture strategy {other}"),
    };
    let mode = match input.mode.as_str() {
        "exact" => SearchMode::Exact,
        "probability" => SearchMode::Probability,
        other => panic!("unknown fixture mode {other}"),
    };
    SearchConfig {
        prompt: input.prompt,
        target: input.target,
        strategy,
        mode,
        budget: input.budget,
        max_results: input.max_results,
    }
}

pub(crate) fn cases() -> Vec<Value> {
    let mut source: Value = serde_json::from_str(REFERENCE).expect("valid search fixture JSON");
    match source["cases"].take() {
        Value::Array(cases) => cases,
        _ => panic!("search fixture must include cases"),
    }
}
