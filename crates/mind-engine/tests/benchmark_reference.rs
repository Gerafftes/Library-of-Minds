use mind_engine::VOCAB_SIZE;
use mind_engine::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use mind_engine::benchmark::{Task, evaluate, inference_budget};
use serde_json::Value;

#[test]
fn raw_answers_teacher_forcing_entropy_and_baselines_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/benchmark-reference.json"
    ))
    .unwrap();
    let mut constant = vec![0; ADDRESS_BYTES];
    constant[ADDRESS_BYTES - VOCAB_SIZE + usize::from(b'4')] = 127;
    for (name, address) in [
        ("bias_four", BabelAddress::from_bytes(&constant).unwrap()),
        ("seeded", BabelAddress::seeded(691, 2)),
    ] {
        let case = &fixture[name];
        let suite: Vec<Task> = serde_json::from_value(case["examples"].clone()).unwrap();
        let profile = evaluate(&BabelMind::new(address), &suite);
        assert_eq!(profile.model_id, case["model_id"]);
        assert_eq!(profile.inference_calls, inference_budget(&suite));
        assert!(!profile.evidence);
        let actual = serde_json::to_value(profile).unwrap();
        for (field, expected) in case["expected"].as_object().unwrap() {
            let tolerance = match field.as_str() {
                "mean_log_probability" | "mean_output_entropy" => 3e-5,
                _ => 1e-12,
            };
            assert!(
                (actual[field].as_f64().unwrap() - expected.as_f64().unwrap()).abs() <= tolerance,
                "{name} {field}: expected {expected}, got {}",
                actual[field]
            );
        }
        let expected = case["examples"].as_array().unwrap();
        for (i, row) in actual["examples"].as_array().unwrap().iter().enumerate() {
            assert_eq!(row["generated"], expected[i]["generated"]);
            assert_eq!(row["exact_match"], expected[i]["exact_match"]);
            assert_eq!(row["shuffled_target"], expected[i ^ 1]["target"]);
            for metric in ["mean_log_probability", "mean_output_entropy"] {
                assert!(
                    (row[metric].as_f64().unwrap() - expected[i][metric].as_f64().unwrap()).abs()
                        <= 3e-5,
                    "{name} example {i} {metric}"
                );
            }
        }
    }
}
