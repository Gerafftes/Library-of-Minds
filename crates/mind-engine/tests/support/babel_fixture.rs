use mind_engine::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use mind_engine::create_model;
use mind_engine::search::{BabelSearchConfig, BabelSearchStrategy, SearchMode};
use serde_json::Value;

pub(crate) fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/babel-reference.json"
    ))
    .expect("valid Python Babel reference")
}

pub(crate) fn model(entry: &Value) -> BabelMind {
    let seed = || entry["seed"].as_str().unwrap().parse::<u64>().unwrap();
    let address = match entry["kind"].as_str().unwrap() {
        "converted" => return BabelMind::convert_v1(&create_model(seed())),
        "seeded" => BabelAddress::seeded(seed(), entry["index"].as_u64().unwrap() as u32),
        "zero" => BabelAddress::from_bytes(&vec![0; ADDRESS_BYTES]).unwrap(),
        "maximum" => BabelAddress::from_bytes(&vec![255; ADDRESS_BYTES]).unwrap(),
        "minimum-weights" => BabelAddress::from_bytes(&vec![128; ADDRESS_BYTES]).unwrap(),
        "pattern" => {
            let raw: Vec<_> = (0..=u8::MAX).cycle().take(ADDRESS_BYTES).collect();
            BabelAddress::from_bytes(&raw).unwrap()
        }
        other => panic!("unknown model fixture {other}"),
    };
    BabelMind::new(address)
}

pub(crate) fn search(entry: &Value) -> BabelSearchConfig {
    let strategy = if entry["strategy"] == "random" {
        BabelSearchStrategy::Random { seed: u64::MAX }
    } else {
        let mut raw = vec![0; ADDRESS_BYTES];
        raw[ADDRESS_BYTES - 256 + 0x34] = 127;
        BabelSearchStrategy::Sequential {
            start: BabelAddress::from_bytes(&raw).unwrap(),
        }
    };
    let mode = if entry["mode"] == "exact" {
        SearchMode::Exact
    } else {
        SearchMode::Probability
    };
    BabelSearchConfig {
        prompt: entry["prompt"].as_str().unwrap().into(),
        target: entry["target"].as_str().unwrap().into(),
        strategy,
        mode,
        budget: entry["candidates"].as_array().unwrap().len() as u32,
        max_results: entry["max_results"].as_u64().unwrap() as u32,
    }
}
