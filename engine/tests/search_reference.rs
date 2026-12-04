#[path = "support/search_fixture.rs"]
mod fixture;

use std::collections::HashSet;

use mind_engine::search::{
    SearchConfig, SearchMode, SearchSession, SearchStatus, SearchStrategy, score_target,
};
use mind_engine::{create_model, parse_address};
use serde_json::{Value, json};

const LOG_TOLERANCE_PER_BYTE: f64 = 3e-5;

fn assert_log_probability(actual: f64, expected: f64, byte_count: usize) {
    assert!(
        (actual - expected).abs() <= LOG_TOLERANCE_PER_BYTE * byte_count as f64,
        "expected {expected}, got {actual} for {byte_count} bytes"
    );
}

fn finish(session: &mut SearchSession) {
    for _ in 0..10_000 {
        if session.progress().status != SearchStatus::Running {
            return;
        }
        session.step(3, || 0.0);
    }
    panic!("fixture search did not finish in bound");
}

#[test]
fn matches_python_addresses_exact_hits_probabilities_and_greedy_bytes() {
    let mut saw_high_score_without_exact_match = false;
    for case in fixture::cases() {
        let config = fixture::config(&case["config"]);
        let candidates = case["candidates"].as_array().unwrap();
        let exact_count = candidates
            .iter()
            .filter(|row| row["exact_match"] == true)
            .count();
        for (index, row) in candidates.iter().enumerate() {
            let address = parse_address(row["address"].as_str().unwrap()).unwrap();
            assert_eq!(config.strategy.address_at(index as u32 + 1), Some(address));
            if let Some(expected) = row["total_log_probability"].as_f64() {
                let actual = score_target(
                    &create_model(address),
                    &config.prompt,
                    config.target.as_bytes(),
                );
                assert_log_probability(actual, expected, config.target.len());
            }
        }
        let mut ranked: Vec<_> = candidates
            .iter()
            .filter(|row| config.mode == SearchMode::Probability || row["exact_match"] == true)
            .collect();
        if config.mode == SearchMode::Probability {
            ranked.sort_by(|first, second| {
                second["mean_log_probability"]
                    .as_f64()
                    .unwrap()
                    .total_cmp(&first["mean_log_probability"].as_f64().unwrap())
            });
        }
        ranked.truncate(config.max_results as usize);
        let target_length = config.target.len();
        let budget = config.budget;
        let mode = config.mode;
        let mut session = SearchSession::new(config).unwrap();
        finish(&mut session);
        let progress = session.progress();
        let expected_status = if candidates.len() < budget as usize {
            SearchStatus::Exhausted
        } else {
            SearchStatus::Completed
        };
        assert_eq!(progress.status, expected_status, "{}", case["name"]);
        assert_eq!(progress.checked as usize, candidates.len());
        assert_eq!(progress.remaining, budget - progress.checked);
        assert_eq!(progress.exact_matches as usize, exact_count);
        assert_eq!(session.results().len(), ranked.len());
        let actual = serde_json::to_value(session.results()).unwrap();
        for (actual, expected) in actual.as_array().unwrap().iter().zip(ranked) {
            for field in [
                "address",
                "position",
                "weight_hash",
                "generated_bytes",
                "exact_match",
            ] {
                assert_eq!(actual[field], expected[field], "{} {field}", case["name"]);
            }
            for (field, bytes) in [
                ("total_log_probability", target_length),
                ("mean_log_probability", 1),
            ] {
                if let Some(expected) = expected[field].as_f64() {
                    assert_log_probability(actual[field].as_f64().unwrap(), expected, bytes);
                } else {
                    assert_eq!(actual[field], Value::Null);
                }
            }
            assert_eq!(actual["duration_ms"], json!(0.0));
            saw_high_score_without_exact_match |=
                mode == SearchMode::Probability && actual["exact_match"] == false;
        }
    }
    assert!(saw_high_score_without_exact_match);
}

#[test]
fn strategy_order_is_versioned_lossless_and_duplicate_free() {
    let sequence = SearchStrategy::Sequential {
        start: u64::MAX - 1,
    };
    assert_eq!(sequence.version(), "sequential-u64-v1");
    assert_eq!(sequence.address_at(0), None);
    assert_eq!(sequence.address_at(1), Some(u64::MAX - 1));
    assert_eq!(sequence.address_at(2), Some(u64::MAX));
    assert_eq!(sequence.address_at(3), None);
    let random = SearchStrategy::Random { seed: u64::MAX };
    assert_eq!(random.version(), "splitmix64-permutation-v1");
    let addresses: HashSet<_> = (1..=10_000)
        .map(|position| random.address_at(position).unwrap())
        .collect();
    assert_eq!(addresses.len(), 10_000);
    assert!(addresses.iter().any(|&address| address > i64::MAX as u64));
    assert!(addresses.iter().any(|&address| address < 1 << 63));
    assert_ne!(random.address_at(u32::MAX), random.address_at(1));
}

#[test]
fn pause_resume_and_cancel_keep_budget_and_ranking_consistent() {
    let config = || SearchConfig {
        prompt: "What is 2+2?".into(),
        target: "4".into(),
        strategy: SearchStrategy::Sequential { start: 223 },
        mode: SearchMode::Probability,
        budget: 8,
        max_results: 2,
    };
    let mut session = SearchSession::new(config()).unwrap();
    session.step(1, || 0.0);
    session.pause();
    assert_eq!(session.progress().status, SearchStatus::Paused);
    let paused = session.progress().checked;
    session.step(16, || panic!("paused work must not read the clock"));
    assert_eq!(session.progress().checked, paused);
    session.resume();
    finish(&mut session);
    let mut fresh = SearchSession::new(config()).unwrap();
    finish(&mut fresh);
    assert_eq!(
        serde_json::to_value(session.results()).unwrap(),
        serde_json::to_value(fresh.results()).unwrap()
    );
    assert_eq!(session.progress().checked, 8);
    assert_eq!(session.results().len(), 2);
    let mut stopped = SearchSession::new(config()).unwrap();
    stopped.step(1, || 0.0);
    stopped.cancel();
    stopped.resume();
    assert_eq!(stopped.progress().status, SearchStatus::Stopped);
    let checked = stopped.progress().checked;
    stopped.step(16, || panic!("stopped work must not read the clock"));
    assert_eq!(stopped.progress().checked, checked);
    assert!(stopped.results().is_empty());
}

#[test]
fn rejects_empty_target_and_out_of_range_budgets() {
    for (target, budget, max_results) in [("", 1, 1), ("a", 0, 1), ("a", 1, 0), ("a", 1, 1001)] {
        assert!(
            SearchSession::new(SearchConfig {
                prompt: String::new(),
                target: target.into(),
                strategy: SearchStrategy::Random { seed: 0 },
                mode: SearchMode::Exact,
                budget,
                max_results,
            })
            .is_err()
        );
    }
}
