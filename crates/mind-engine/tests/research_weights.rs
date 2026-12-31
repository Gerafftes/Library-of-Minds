use std::collections::BTreeSet;

use mind_engine::babel::{ADDRESS_BYTES, BabelAddress, decode_address, encode_weights};
use mind_engine::research_weights::{
    Change, Distribution, MutationConfig, MutationMethod, TensorGroup, generate, mutate,
    statistics, tensor_catalog,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct GeneratedCase {
    distribution: Distribution,
    seed: String,
    model_id: String,
}

#[derive(Deserialize)]
struct MutationCase {
    seed: String,
    config: MutationConfig,
    changes: Vec<Change>,
    child_id: String,
}

#[derive(Deserialize)]
struct Reference {
    generators: Vec<GeneratedCase>,
    parent_pattern: Vec<i8>,
    parent_id: String,
    mutations: Vec<MutationCase>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/weight-reference.json"
    ))
    .unwrap()
}

#[test]
fn all_generators_match_python_and_round_trip_exactly() {
    let mut identities = BTreeSet::new();
    for case in reference().generators {
        let seed = case.seed.parse().unwrap();
        let address = generate(case.distribution, seed);
        assert_eq!(address.model_id(), case.model_id, "{:?}", case.distribution);
        assert!(identities.insert(case.model_id));
        assert_eq!(generate(case.distribution, seed), address);
        assert_ne!(generate(case.distribution, seed - 1), address);
        assert_eq!(encode_weights(&decode_address(&address)), address);
        assert_eq!(
            BabelAddress::from_file(&address.to_file()).unwrap(),
            address
        );
    }
}

#[test]
fn structured_samplers_preserve_their_declared_controls() {
    let architecture = generate(Distribution::ArchitectureAware, 226);
    let sparse = generate(Distribution::Sparse, 226);
    let layer_specific = generate(Distribution::LayerSpecific, 226);
    for tensor in tensor_catalog() {
        let range = tensor.start..tensor.start + tensor.count;
        let original = &architecture.as_bytes()[range.clone()];
        let masked = &sparse.as_bytes()[range.clone()];
        let varied = &layer_specific.as_bytes()[range];
        if tensor.shape.len() == 2 {
            assert!(masked.iter().zip(original).all(|(&m, &v)| m == 0 || m == v));
            let zero_fraction =
                masked.iter().filter(|&&m| m == 0).count() as f64 / tensor.count as f64;
            assert!((0.69..0.82).contains(&zero_fraction), "{}", tensor.name);
        } else {
            let expected = if tensor.is_bias { 0 } else { 64 };
            assert!(original.iter().all(|&code| code == expected));
            assert_eq!(original, masked);
            assert!(varied.iter().any(|&code| code != expected));
        }
    }
}

#[test]
fn mutations_match_python_leave_the_parent_intact_and_replay_losslessly() {
    let fixture = reference();
    let bytes: Vec<_> = fixture
        .parent_pattern
        .iter()
        .map(|&code| code as u8)
        .cycle()
        .take(ADDRESS_BYTES)
        .collect();
    let parent = BabelAddress::from_bytes(&bytes).unwrap();
    assert_eq!(parent.model_id(), fixture.parent_id);
    for case in fixture.mutations {
        let seed = case.seed.parse().unwrap();
        let (child, changes) = mutate(&parent, &case.config, seed).unwrap();
        assert_eq!(changes, case.changes);
        assert_eq!(child.model_id(), case.child_id);
        assert_ne!(child, parent);
        assert_eq!(parent.as_bytes(), bytes);
        assert_eq!(
            mutate(&parent, &case.config, seed).unwrap(),
            (child.clone(), changes.clone())
        );
        let mut reconstructed = bytes.clone();
        for change in changes {
            assert_eq!(reconstructed[change.index] as i8, change.before);
            assert_ne!(change.before, change.after);
            assert!(change.before.abs_diff(change.after) <= case.config.strength);
            reconstructed[change.index] = change.after as u8;
        }
        assert_eq!(child.as_bytes(), reconstructed);
    }
}

#[test]
fn layer_bias_and_norm_filters_intersect_selected_tensors() {
    let parent = generate(Distribution::Uniform, 0);
    let catalog = tensor_catalog();
    for method in [
        MutationMethod::Bias,
        MutationMethod::LayerNorm,
        MutationMethod::Layer,
    ] {
        let config = MutationConfig {
            method,
            rate: 1.0,
            max_changes: 100,
            strength: 8,
            tensors: catalog
                .iter()
                .filter(|t| t.layer.starts_with("blocks.layers."))
                .map(|t| t.name.into())
                .collect(),
        };
        let (_, changes) = mutate(&parent, &config, 0).unwrap();
        assert_eq!(changes.len(), 100);
        assert!(changes.windows(2).all(|pair| pair[0].index < pair[1].index));
        let owners: Vec<_> = changes
            .iter()
            .map(|c| {
                catalog
                    .iter()
                    .find(|t| (t.start..t.start + t.count).contains(&c.index))
                    .unwrap()
            })
            .collect();
        assert!(
            owners
                .iter()
                .all(|t| config.tensors.iter().any(|name| name == t.name))
        );
        match method {
            MutationMethod::Layer => assert!(owners.iter().all(|t| t.layer == owners[0].layer)),
            MutationMethod::LayerNorm => {
                assert!(owners.iter().all(|t| t.group == TensorGroup::LayerNorm))
            }
            MutationMethod::Bias => assert!(owners.iter().all(|t| t.is_bias)),
            _ => unreachable!(),
        }
    }
}

#[test]
fn mutation_rate_cap_bounds_and_impossible_scopes_are_explicit() {
    let parent = BabelAddress::from_bytes(&vec![128; ADDRESS_BYTES]).unwrap();
    for (rate, expected) in [
        (0.00001, 1),
        (0.0001, 11),
        (0.001, 108),
        (0.01, 1083),
        (0.05, 5414),
    ] {
        let config = MutationConfig {
            rate,
            strength: 1,
            ..MutationConfig::default()
        };
        let (_, changes) = mutate(&parent, &config, 1).unwrap();
        assert_eq!(changes.len(), expected);
        assert!(changes.iter().all(|c| (c.before, c.after) == (-128, -127)));
    }
    let max_parent = BabelAddress::from_bytes(&vec![127; ADDRESS_BYTES]).unwrap();
    let config = MutationConfig {
        rate: 1.0,
        strength: 1,
        max_changes: 7,
        ..MutationConfig::default()
    };
    let (_, changes) = mutate(&max_parent, &config, 10).unwrap();
    assert_eq!(changes.len(), 7);
    assert!(changes.iter().all(|c| (c.before, c.after) == (127, 126)));
    let invalid = [
        MutationConfig {
            rate: f64::NAN,
            ..config.clone()
        },
        MutationConfig {
            rate: 0.0,
            ..config.clone()
        },
        MutationConfig {
            rate: 1.1,
            ..config.clone()
        },
        MutationConfig {
            strength: 0,
            ..config.clone()
        },
        MutationConfig {
            max_changes: 0,
            ..config.clone()
        },
        MutationConfig {
            tensors: vec!["typo".into()],
            ..config.clone()
        },
        MutationConfig {
            method: MutationMethod::Bias,
            tensors: vec!["byte_head.weight".into()],
            ..config.clone()
        },
        MutationConfig {
            method: MutationMethod::Sparsity,
            ..config
        },
    ];
    for invalid_config in invalid {
        assert!(mutate(&parent, &invalid_config, 0).is_err());
    }
    let sparse_config = MutationConfig {
        method: MutationMethod::Sparsity,
        strength: 2,
        ..Default::default()
    };
    let mut sparse_parent = vec![0; ADDRESS_BYTES];
    let zero = BabelAddress::from_bytes(&sparse_parent).unwrap();
    assert!(mutate(&zero, &sparse_config, 0).is_err());
    sparse_parent[0] = 127;
    sparse_parent[1] = -2_i8 as u8;
    let sparse_parent = BabelAddress::from_bytes(&sparse_parent).unwrap();
    let (child, changes) = mutate(&sparse_parent, &sparse_config, 0).unwrap();
    assert_eq!(
        changes,
        [Change {
            index: 1,
            before: -2,
            after: 0
        }]
    );
    assert_eq!(&child.as_bytes()[..2], &[127, 0]);
}

#[test]
fn tensor_model_and_layer_statistics_use_decoded_scales_and_signed_bins() {
    let mut bytes = vec![0; ADDRESS_BYTES];
    bytes[0] = 128; // matrix row 0, column 0: −0.125
    bytes[1] = 127; // row 0, column 1: 127/1024
    bytes[64] = 64; // row 1, column 0: 0.0625
    bytes[ADDRESS_BYTES - 1] = 64; // final bias uses 1/256
    let stats = statistics(&BabelAddress::from_bytes(&bytes).unwrap());
    let tensor = &stats.tensors[0];
    assert_eq!(tensor.matrix_one_norm, Some(192.0 / 1024.0));
    assert_eq!(tensor.matrix_infinity_norm, Some(255.0 / 1024.0));
    assert_eq!(stats.tensors.last().unwrap().matrix_one_norm, None);
    assert_eq!(stats.model.count, ADDRESS_BYTES);
    assert_eq!(
        stats.model.histogram.iter().sum::<u32>() as usize,
        ADDRESS_BYTES
    );
    assert_eq!(stats.model.histogram[0], 1);
    assert_eq!(stats.model.histogram[192], 2);
    assert_eq!(stats.model.histogram[255], 1);
    assert_eq!(
        stats.model.zero_fraction,
        (ADDRESS_BYTES - 4) as f64 / ADDRESS_BYTES as f64
    );
    assert_eq!(stats.model.boundary_fraction, 2.0 / ADDRESS_BYTES as f64);
    assert_eq!(stats.model.positive_fraction, 3.0 / ADDRESS_BYTES as f64);
    assert_eq!(stats.model.negative_fraction, 1.0 / ADDRESS_BYTES as f64);
    assert_eq!(stats.model.min, -0.125);
    assert_eq!(stats.model.max, 0.25);
    let values = [
        -128.0_f64 / 1024.0,
        127.0 / 1024.0,
        64.0 / 1024.0,
        64.0 / 256.0,
    ];
    let mean = values.iter().sum::<f64>() / ADDRESS_BYTES as f64;
    let squares = values.iter().map(|v| v * v).sum::<f64>();
    assert_eq!(stats.model.mean, mean);
    assert_eq!(
        stats.model.std_dev,
        (squares / ADDRESS_BYTES as f64 - mean.powi(2)).sqrt()
    );
    assert_eq!(stats.model.l2_norm, squares.sqrt());
    assert_eq!(
        stats.model.l1_norm,
        values.iter().map(|v| v.abs()).sum::<f64>()
    );
    assert_eq!(stats.layers.len(), 4);
    assert_eq!(
        stats.layers.iter().map(|l| l.stats.count).sum::<usize>(),
        ADDRESS_BYTES
    );
    assert_eq!(
        stats.layers[0].stats.histogram[128] as usize,
        stats.layers[0].stats.count - 3
    );
    assert_eq!(stats.tensors.len(), 30);
    let json = serde_json::to_value(stats).unwrap();
    assert_eq!(json["tensors"][0]["group"], "embedding");
    assert_eq!(json["tensors"][0]["name"], "token_embedding.weight");
}
