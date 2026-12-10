use mind_engine::babel::{BabelMind, encode_weights};
use mind_engine::benchmark::{Split, v2};
use mind_engine::evolution::{Archive, Config, FrozenCoreConfig, Method, Origin, Session};
use mind_engine::guided::frozen_core::{Benchmark, Condition, Suite};
use mind_engine::guided::parameter_mask::{Mask, MutationSize, Scope};
use mind_engine::guided::{FrozenCoreFitness, frozen_core};
use mind_engine::research_weights::Distribution;
use serde_json::json;

fn config(scope: Scope, method: Method) -> Config {
    Config {
        method,
        distribution: Distribution::Uniform,
        rounds: 2,
        population: 4,
        parents: 2,
        elites: 1,
        immigrants: 0.25,
        patience: 0,
        max_calls: 389,
        frozen_core: Some(FrozenCoreConfig {
            scope,
            initialization_seed: "226".into(),
            benchmark: Benchmark::Character,
            mutation_size: MutationSize::Absolute { count: 11 },
            fitness: FrozenCoreFitness::Combined,
            cache_readout: true,
        }),
        ..Config::default()
    }
}

fn finish(mut s: Session) -> Archive {
    while !s.stopped() {
        s.step(0).unwrap();
    }
    s.finish("test".into()).unwrap()
}

#[test]
fn all_proposals_preserve_the_mask_and_can_be_rebuilt() {
    let root = encode_weights(&mind_engine::generate_weights(226));
    for (scope, mutable, frozen) in [
        (Scope::FullModel, 108_288, 0),
        (Scope::FrozenCore, 41_216, 67_072),
        (Scope::OutputOnly, 16_640, 91_648),
    ] {
        let mask = Mask::new(scope);
        let description = mask.description();
        assert_eq!(
            (
                description.mutable_parameters,
                description.frozen_parameters
            ),
            (mutable, frozen)
        );
        assert_eq!(
            description.mutable_tensors.len(),
            match scope {
                Scope::FullModel => 30,
                Scope::FrozenCore => 4,
                Scope::OutputOnly => 2,
            }
        );
        if scope != Scope::FullModel {
            assert!(
                description
                    .frozen_tensors
                    .contains(&"blocks.norm.weight".into())
            );
            assert!(
                description
                    .frozen_tensors
                    .contains(&"blocks.norm.bias".into())
            );
        }
        for method in [Method::Evolution, Method::Random] {
            assert!(Session::new(config(scope, method), vec![root.clone()]).is_err());
            let archive = finish(Session::new(config(scope, method), vec![]).unwrap());
            assert_eq!(archive.work.inference_calls, 384);
            assert_eq!(archive.stop_reason, "inference_budget");
            assert_eq!(archive.restore(0).unwrap(), root);
            let provenance = archive.frozen_core.as_ref().unwrap();
            assert_eq!(
                provenance.frozen_after.as_ref(),
                Some(&provenance.frozen_before)
            );
            let imported = Archive::from_json(&serde_json::to_string(&archive).unwrap()).unwrap();
            for i in 0..imported.records.len() {
                let address = imported.restore(i).unwrap();
                assert!(mask.same_frozen(&root, &address));
                if let Origin::Mutation { changes, .. } = &imported.records[i].origin {
                    assert_eq!(changes.len(), 11);
                    assert!(
                        changes.iter().all(|c| c.before.abs_diff(c.after)
                            <= config(scope, method).mutation.strength)
                    );
                }
            }
            let winner = imported.winner.unwrap();
            assert_eq!(
                imported.lineage(winner).unwrap().restore().unwrap(),
                imported.restore(winner).unwrap()
            );
            assert!(mind_engine::research_cohort::describe(&imported).is_ok());
            let work = imported.work.frozen_core.as_ref().unwrap();
            assert!(work.independent_samples > 0);
            assert_eq!(work.readouts, 384);
            assert_eq!(
                work.transformer_calls,
                if scope == Scope::OutputOnly { 8 } else { 384 }
            );
            assert_eq!(work.mutations > 0, method == Method::Evolution);
        }
    }
}

#[test]
fn relative_sizes_use_the_selected_tensor_count_and_checkpoints_replay() {
    for (scope, expected) in [
        (Scope::FullModel, 108),
        (Scope::FrozenCore, 41),
        (Scope::OutputOnly, 17),
    ] {
        let mut c = config(scope, Method::Evolution);
        c.frozen_core.as_mut().unwrap().mutation_size = MutationSize::Relative;
        let mut s = Session::new(c.clone(), vec![]).unwrap();
        for _ in 0..8 {
            s.step(5).unwrap();
        }
        let checkpoint = s.checkpoint(9).unwrap();
        let resumed = finish(Session::resume_checkpoint(&checkpoint).unwrap());
        let direct = finish(Session::new(c, vec![]).unwrap());
        assert_eq!(json!(resumed.records), json!(direct.records));
        assert_eq!(resumed.winner_hex, direct.winner_hex);
        let work = resumed.work.frozen_core.as_ref().unwrap();
        assert_eq!(work.mutated_codes, u64::from(work.mutations) * expected);
        assert_eq!(resumed.work.guided.as_ref().unwrap().resumed_calls, 64);
    }
}

#[test]
fn invalid_masks_and_forged_lineage_are_rejected() {
    let mut c = config(Scope::OutputOnly, Method::Evolution);
    c.frozen_core.as_mut().unwrap().mutation_size = MutationSize::Absolute { count: 16_641 };
    assert!(Session::new(c, vec![]).is_err());
    let a = finish(Session::new(config(Scope::OutputOnly, Method::Evolution), vec![]).unwrap());
    let who = a
        .records
        .iter()
        .position(|r| matches!(r.origin, Origin::Mutation { .. }))
        .unwrap();
    let mut value = json!(a);
    value["records"][who]["origin"]["changes"][0]["index"] = json!(0);
    assert!(Archive::from_json(&value.to_string()).is_err());
}

#[test]
fn independent_tests_separate_input_encoding_and_target_coding() {
    let suite = Suite {
        benchmark: Benchmark::Retrieval,
        split: Split::Discovery,
        condition: Condition::Base,
        seed: 7211,
        rounds: 2,
    };
    let discovery = suite.bank().unwrap();
    let validation = Suite {
        split: Split::Validation,
        ..suite
    }
    .bank()
    .unwrap();
    let held = Suite {
        split: Split::HeldOut,
        ..suite
    };
    let base = held.bank().unwrap();
    v2::assert_disjoint([
        discovery.tasks.as_slice(),
        validation.tasks.as_slice(),
        base.tasks.as_slice(),
    ])
    .unwrap();
    let input = Suite {
        condition: Condition::InputSymbols,
        ..held
    }
    .bank()
    .unwrap();
    let coding = Suite {
        condition: Condition::TargetCoding,
        ..held
    }
    .bank()
    .unwrap();
    for ((a, b), c) in base.tasks.iter().zip(&input.tasks).zip(&coding.tasks) {
        assert_ne!(a.prompt, b.prompt);
        assert_eq!(a.target, b.target);
        assert_eq!(a.prompt, c.prompt);
        assert_ne!(a.target, c.target);
    }
    let model = BabelMind::new(encode_weights(&mind_engine::generate_weights(226)));
    let report = frozen_core::assess(&model, Benchmark::Retrieval, 7211, 2, 7, false).unwrap();
    assert_eq!(report.validation.controls.constant.exact, 0.25);
    assert_eq!(report.validation.controls.first_value.unwrap().exact, 0.50);
    assert_eq!(report.validation.controls.position.pair_exact, Some(1.0));
    assert_eq!(report.held_out[2].controls.position.pair_exact, Some(0.0));
    assert_eq!(
        report.held_out[4]
            .matched_base
            .as_ref()
            .unwrap()
            .mean_total_variation,
        0.0
    );
}
