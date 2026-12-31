use mind_engine::{
    CONTEXT_LENGTH, PARAMETER_COUNT, create_model, export_model, import_model, parse_address,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    address: String,
    hash: String,
    generations: Vec<Generation>,
    forward: Vec<Forward>,
}

#[derive(Deserialize)]
struct Generation {
    prompt: String,
    count: usize,
    valid_utf8: bool,
    bytes_hex: String,
}

#[derive(Deserialize)]
struct Forward {
    tokens: Vec<u8>,
    logits: Vec<Vec<f32>>,
}

#[test]
fn reference_addresses_weights_logits_and_greedy_bytes_agree() {
    let reference: Reference = serde_json::from_str(include_str!(
        "../../../tests/fixtures/python-reference.json"
    ))
    .unwrap();
    let mut max_error = 0.0_f32;
    for case in reference.cases {
        let address = parse_address(&case.address).unwrap();
        let model = create_model(address);
        assert_eq!(model.hash_weights(), case.hash, "{address}");
        assert_eq!(
            model.get_model_statistics().parameter_count,
            PARAMETER_COUNT
        );
        for generation in case.generations {
            let bytes =
                model.generate_text(&generation.prompt, generation.count, generation.valid_utf8);
            let actual: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
            assert_eq!(
                actual, generation.bytes_hex,
                "{address} {:?}",
                generation.prompt
            );
            if generation.valid_utf8 {
                assert!(std::str::from_utf8(&bytes).is_ok());
            }
        }
        for forward in case.forward {
            let logits = model.forward(&forward.tokens).unwrap();
            assert_eq!(logits.len(), forward.logits.len());
            for (position, (actual, expected)) in logits.iter().zip(forward.logits).enumerate() {
                assert_eq!(actual.len(), expected.len());
                for (token, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
                    let error = (actual - expected).abs();
                    max_error = max_error.max(error);
                    assert!(
                        error <= 2e-5 + 2e-5 * expected.abs(),
                        "{address}, position {position}, token {token}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
    eprintln!("Maximum absolute Python/Rust logit deviation: {max_error:.7e}");
}

#[test]
fn checks_unsigned_addresses_without_truncating_the_high_bits() {
    for (input, expected) in [
        ("0", 0),
        ("0X100000000", 1 << 32),
        (" 18446744073709551615 ", u64::MAX),
        ("0xffffffffffffffff", u64::MAX),
    ] {
        assert_eq!(parse_address(input), Ok(expected));
    }
    for input in [
        "",
        "-1",
        "12.0",
        "NaN",
        "0x",
        "0x+1",
        "18446744073709551616",
        "0x10000000000000000",
    ] {
        assert!(parse_address(input).is_err(), "{input}");
    }
}

#[test]
fn logits_are_causal_and_context_has_a_fixed_byte_window() {
    let mind = create_model(42);
    let first = mind.forward(b"ABCd").unwrap();
    let second = mind.forward(b"ABef").unwrap();
    assert_eq!(first[..2], second[..2]);
    assert_ne!(first[2..], second[2..]);
    assert_eq!(mind.forward(b"AB").unwrap(), first[..2]);
    assert!(mind.forward(b"").is_err());
    assert!(mind.forward(&[b'a'; CONTEXT_LENGTH + 1]).is_err());
    assert!(mind.generate_text("Babel", 0, true).is_empty());
    assert_eq!(
        mind.generate_text("", 3, false),
        mind.generate_text("\0", 3, false)
    );
    let suffix = "ä".repeat(CONTEXT_LENGTH / 2);
    assert_eq!(
        mind.generate_text(&suffix, 3, false),
        mind.generate_text(&format!("discarded{suffix}"), 3, false)
    );
}

#[test]
fn checkpoint_roundtrip_checks_every_weight_and_rejects_corruption() {
    let mind = create_model(u64::MAX);
    let bytes = export_model(&mind).unwrap();
    let restored = import_model(&bytes).unwrap();
    assert_eq!(restored.address(), mind.address());
    assert_eq!(restored.hash_weights(), mind.hash_weights());
    assert_eq!(
        restored.generate_text("Library", 8, true),
        mind.generate_text("Library", 8, true)
    );
    assert!(import_model(&bytes[..100]).is_err());
    let mut changed = bytes;
    *changed.last_mut().unwrap() ^= 1;
    assert!(import_model(&changed).is_err());
}

#[test]
fn explorer_returns_the_advertised_matrix_shapes() {
    let mind = create_model(829173624);
    let stats = mind.get_model_statistics();
    assert_eq!(stats.matrices.len(), 11);
    for info in stats.matrices {
        let matrix = mind.get_weight_matrix(info.name).unwrap();
        assert_eq!(matrix.values.len(), info.rows * info.columns);
    }
    assert!(mind.get_weight_matrix("byte_head.bias").is_none());
}
