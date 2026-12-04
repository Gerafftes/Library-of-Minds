#[path = "support/babel_fixture.rs"]
mod fixture;

use std::collections::HashSet;

use mind_engine::babel::{
    ADDRESS_BYTES, BabelAddress, BabelMind, FILE_BYTES, FILE_MAGIC, decode_address, encode_weights,
};
use mind_engine::search::{
    BabelSearchConfig, BabelSearchStrategy, MAX_BABEL_RESULTS, SearchMode, SearchSession,
    SearchStatus,
};
use serde_json::{Value, json};

#[test]
fn round_trips_full_tensor_stream_and_every_signed_q8_code() {
    let bytes: Vec<u8> = (0..=u8::MAX).cycle().take(ADDRESS_BYTES).collect();
    let address = BabelAddress::from_bytes(&bytes).unwrap();
    let tensors = decode_address(&address);
    assert_eq!(encode_weights(&tensors).as_bytes(), bytes);
    let mind = BabelMind::new(address);
    let fp32 = mind.get_weight_matrix("token_embedding.weight").unwrap();
    for (byte, &value) in fp32.values[..256].iter().enumerate() {
        assert_eq!(value, (byte as i8) as f32 / 1024.0);
    }
    let histogram = mind.address().histogram();
    assert_eq!(histogram.len(), 256);
    assert!(
        histogram
            .iter()
            .all(|&count| count as usize == ADDRESS_BYTES / 256)
    );
    assert_eq!(mind.metadata().parameter_count, ADDRESS_BYTES);
}

#[test]
fn one_parameter_round_trips_all_256_codes() {
    let mut raw = vec![0; ADDRESS_BYTES];
    for code in 0..=u8::MAX {
        raw[0] = code;
        let address = BabelAddress::from_bytes(&raw).unwrap();
        let mind = BabelMind::new(address.clone());
        let matrix = mind.get_weight_matrix("token_embedding.weight").unwrap();
        assert_eq!(matrix.values[0], f32::from(code as i8) / 1024.0);
        assert_eq!(encode_weights(&decode_address(&address)).as_bytes(), raw);
    }
}

#[test]
fn address_arithmetic_and_file_validation_cover_boundary_cases() {
    let mut raw = vec![0; ADDRESS_BYTES];
    raw[..3].copy_from_slice(&[255, 255, 1]);
    let mut carry = BabelAddress::from_bytes(&raw).unwrap();
    assert!(carry.increment());
    assert_eq!(&carry.as_bytes()[..4], &[0, 0, 2, 0]);
    assert!(carry.decrement());
    assert_eq!(carry.as_bytes(), raw);
    let mut edge = BabelAddress::from_bytes(&vec![0; ADDRESS_BYTES]).unwrap();
    assert!(!edge.decrement());
    assert!(edge.as_bytes().iter().all(|&byte| byte == 255));
    assert!(!edge.increment());
    assert!(edge.as_bytes().iter().all(|&byte| byte == 0));

    let file = carry.to_file();
    assert_eq!(file.len(), FILE_BYTES);
    assert_eq!(&file[..FILE_MAGIC.len()], FILE_MAGIC);
    assert_eq!(BabelAddress::from_file(&file).unwrap().as_bytes(), raw);
    assert_eq!(
        BabelAddress::from_hex(&carry.to_hex()).unwrap().as_bytes(),
        raw
    );
    assert!(BabelAddress::from_file(&file[..file.len() - 1]).is_err());
    let mut altered = file.clone();
    altered[12] ^= 1;
    assert!(BabelAddress::from_file(&altered).is_err());
    let mut altered = file;
    altered[FILE_MAGIC.len()] ^= 1;
    assert!(BabelAddress::from_file(&altered).is_err());
    assert!(BabelAddress::from_bytes(&raw[..raw.len() - 1]).is_err());
    assert!(BabelAddress::from_hex(&"g0".repeat(ADDRESS_BYTES)).is_err());
}

#[test]
fn seeded_samples_are_unique_and_full_random_reaches_all_byte_values() {
    let mut first_words = HashSet::new();
    for index in 0..96 {
        let sample = BabelAddress::seeded(u64::MAX, index);
        assert!(first_words.insert(<[u8; 8]>::try_from(&sample.as_bytes()[..8]).unwrap()));
    }
    let first = BabelAddress::random().unwrap();
    let second = BabelAddress::random().unwrap();
    assert_eq!(first.as_bytes().len(), ADDRESS_BYTES);
    assert_ne!(first.as_bytes(), second.as_bytes());
    assert!(first.histogram().iter().all(|&count| count > 0));
}

#[test]
fn independent_python_weights_logits_and_conversion_match() {
    let reference = fixture::reference();
    for entry in reference["models"].as_array().unwrap() {
        let mind = fixture::model(entry);
        let kind = entry["kind"].as_str().unwrap();
        assert_eq!(
            mind.address().model_id(),
            entry["model_id"].as_str().unwrap(),
            "{kind}"
        );
        assert_eq!(
            mind.hash_weights(),
            entry["weight_hash"].as_str().unwrap(),
            "{kind}"
        );
        let tokens: Vec<u8> = serde_json::from_value(entry["tokens"].clone()).unwrap();
        let expected: Vec<f32> = serde_json::from_value(entry["logits"].clone()).unwrap();
        let logits = mind.forward(&tokens).unwrap();
        for (byte, (&actual, &expected)) in logits.last().unwrap().iter().zip(&expected).enumerate()
        {
            let tolerance = 5e-4 + expected.abs() * 1e-5;
            assert!(
                actual.is_finite() && (actual - expected).abs() <= tolerance,
                "{kind}, byte {byte}: expected {expected}, got {actual}"
            );
        }
        assert_eq!(
            json!(mind.generate_text("Babel", 6, false)),
            entry["generated_bytes"],
            "{kind}"
        );
        if kind == "converted" {
            let state = mind.metadata();
            let conversion = serde_json::to_value(state.conversion.unwrap()).unwrap();
            assert_eq!(conversion["source_address"], entry["seed"]);
            assert_eq!(conversion["saturated"], entry["conversion"]["saturated"]);
            for field in ["mae", "rmse", "max_abs_error"] {
                assert!(
                    (conversion[field].as_f64().unwrap()
                        - entry["conversion"][field].as_f64().unwrap())
                    .abs()
                        < 1e-10
                );
            }
            assert!(mind.compare_v1("Babel", 6).is_some());
        }
    }
}

#[test]
fn both_q8_search_modes_match_python_and_return_reversible_hits() {
    for entry in fixture::reference()["searches"].as_array().unwrap() {
        let config = fixture::search(entry);
        let budget = config.budget;
        let target_len = config.target.len();
        let mut session = SearchSession::new_babel(config).unwrap();
        let candidates = entry["candidates"].as_array().unwrap();
        for _ in 0..1000 {
            if session.progress().status != SearchStatus::Running {
                break;
            }
            session.step(3, || 0.0);
        }
        assert_eq!(session.progress().status, SearchStatus::Completed);
        assert_eq!(session.progress().checked, budget);
        let exact_count = candidates
            .iter()
            .filter(|row| row["exact_match"] == true)
            .count();
        assert_eq!(session.progress().exact_matches as usize, exact_count);
        let mut expected: Vec<&Value> = candidates
            .iter()
            .filter(|row| entry["mode"] == "probability" || row["exact_match"] == true)
            .collect();
        if entry["mode"] == "probability" {
            expected.sort_by(|first, second| {
                second["total_log_probability"]
                    .as_f64()
                    .unwrap()
                    .total_cmp(&first["total_log_probability"].as_f64().unwrap())
            });
        }
        expected.truncate(2);
        assert_eq!(session.results().len(), expected.len());
        for (result, expected) in session.results().iter().zip(expected) {
            let actual = serde_json::to_value(result).unwrap();
            for field in [
                "address",
                "position",
                "weight_hash",
                "generated_bytes",
                "exact_match",
            ] {
                assert_eq!(actual[field], expected[field], "{field}");
            }
            let address = session.result_address(result.position).unwrap();
            assert_eq!(address.model_id(), result.address);
            if let Some(expected) = expected["total_log_probability"].as_f64() {
                assert!(
                    (result.total_log_probability.unwrap() - expected).abs()
                        < 5e-4 * target_len as f64
                );
            } else {
                assert!(result.total_log_probability.is_none());
            }
        }
    }
}

#[test]
fn q8_search_caps_raw_retention_and_stops_before_wrap() {
    let config = |max_results| BabelSearchConfig {
        prompt: String::new(),
        target: "4".into(),
        strategy: BabelSearchStrategy::Sequential {
            start: BabelAddress::from_bytes(&vec![255; ADDRESS_BYTES]).unwrap(),
        },
        mode: SearchMode::Probability,
        budget: 4,
        max_results,
    };
    assert!(SearchSession::new_babel(config(MAX_BABEL_RESULTS + 1)).is_err());
    let mut session = SearchSession::new_babel(config(1)).unwrap();
    session.step(1, || 0.0);
    session.pause();
    assert_eq!(session.progress().status, SearchStatus::Paused);
    session.resume();
    session.step(16, || 0.0);
    assert_eq!(session.progress().status, SearchStatus::Exhausted);
    assert_eq!(session.progress().checked, 1);
    assert!(
        session
            .result_address(1)
            .unwrap()
            .as_bytes()
            .iter()
            .all(|&byte| byte == 255)
    );
    assert!(session.result_address(2).is_none());
}
