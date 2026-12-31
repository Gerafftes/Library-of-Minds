use mind_engine::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use mind_engine::behavior::{Config, Group, Limits, Method, Origin, Profile, Run, cell_index};
use mind_engine::benchmark::Split;
use mind_engine::guided::answer_metrics::ProbeKind;
use mind_engine::guided::frozen_core::{Benchmark, Condition, Suite, assess_behavior};
use mind_engine::guided::parameter_mask::{Mask, Scope};
use mind_engine::research_weights::{Distribution, tensor_catalog};
use serde_json::{Value, json};

fn suite(benchmark: Benchmark) -> Suite {
    Suite {
        benchmark,
        split: Split::Discovery,
        condition: Condition::Base,
        seed: 7311,
        rounds: 2,
    }
}

fn config(method: Method, scope: Scope) -> Config {
    Config {
        method,
        scope,
        initialization_seed: "226".into(),
        search_seed: 73001,
        distribution: Distribution::ArchitectureAware,
        initial_population: 3,
        mutation_count: 17,
        mutation_strength: 8,
    }
}

fn bias(values: impl Fn(usize) -> u8) -> BabelAddress {
    let head = tensor_catalog()
        .iter()
        .find(|t| t.name == "byte_head.bias")
        .unwrap();
    let mut bytes = vec![0; ADDRESS_BYTES];
    for (i, code) in bytes[head.start..head.start + head.count]
        .iter_mut()
        .enumerate()
    {
        *code = values(i);
    }
    BabelAddress::from_bytes(&bytes).unwrap()
}

fn imported(name: &str) -> Origin {
    Origin::Imported {
        source: "synthetic".into(),
        name: name.into(),
    }
}

#[test]
fn bins_use_left_closed_intervals_and_include_one() {
    for tick in 1..10 {
        let edge = tick as f64 / 10.0;
        assert_eq!(cell_index(edge, edge).unwrap(), (11 * tick) as usize);
        assert_eq!(
            cell_index(edge.next_down(), edge.next_down()).unwrap(),
            (11 * (tick - 1)) as usize
        );
    }
    assert_eq!(cell_index(0.0, 0.0), Ok(0));
    assert_eq!(cell_index(1.0, 1.0), Ok(99));
    assert!(cell_index(1.0_f64.next_up(), 0.0).is_err());
    assert!(cell_index(f64::NAN, 1.0).is_err());
}

#[test]
fn controlled_banks_preserve_pair_semantics_and_disjoint_tags() {
    let discovery = suite(Benchmark::Retrieval);
    let bank = discovery.behavior_bank().unwrap();
    let profile = Profile::evaluate(
        &bank,
        &BabelMind::new(bias(|i| u8::from(i == b'A' as usize) * 127)),
    );
    assert_eq!(profile.raw_exact, 0.25);
    assert_eq!(profile.pair_exact, Some(0.0));
    assert_eq!(profile.input_sensitivity, 0.0);
    assert_eq!(profile.correct_reaction_rate, 0.125);
    let tags = profile
        .probes
        .iter()
        .find(|p| p.kind == ProbeKind::IrrelevantTag)
        .unwrap();
    assert_eq!((tags.pairs, tags.correct), (24, 6));
    let relevant = profile
        .probes
        .iter()
        .find(|p| p.kind == ProbeKind::RelevantValue)
        .unwrap();
    let distractor = profile
        .probes
        .iter()
        .find(|p| p.kind == ProbeKind::IrrelevantValue)
        .unwrap();
    assert_eq!(relevant.correct, 0);
    assert_eq!(distractor.correct * 4, distractor.pairs);
    for (split, prefix) in [
        (Split::Discovery, b'8'),
        (Split::Validation, b'9'),
        (Split::HeldOut, b'a'),
    ] {
        let suite = Suite { split, ..discovery };
        let modern = suite.behavior_bank().unwrap();
        assert!(
            modern
                .tasks
                .iter()
                .all(|task| task.prompt.as_bytes()[1] == prefix)
        );
        assert_ne!(
            modern.tasks[0].prompt,
            suite.bank().unwrap().tasks[0].prompt
        );
    }
    let test = assess_behavior(
        &BabelMind::new(bias(|_| 0)),
        Benchmark::Retrieval,
        7381,
        2,
        7,
    )
    .unwrap();
    let swapped = test
        .held_out
        .iter()
        .find(|r| r.suite.condition == Condition::Position)
        .unwrap();
    assert_eq!(swapped.controls.position.pair_exact, Some(0.0));
    assert_eq!(test.held_out[0].controls.position.pair_exact, Some(1.0));
    assert!(
        test.held_out
            .iter()
            .find(|r| r.suite.condition == Condition::BothSymbols)
            .unwrap()
            .profile
            .examples
            .iter()
            .all(|e| b"EFGH".contains(&e.task.target.as_bytes()[0]))
    );
}

#[test]
fn maps_retain_full_addresses_and_rank_even_when_quality_is_zero() {
    let mut run = Run::mapping(
        suite(Benchmark::Character),
        Group::UniformRandom,
        "synthetic".into(),
        40,
        Limits::default(),
    )
    .unwrap();
    let mut tied = [bias(|_| 0), bias(|_| 1)];
    tied.sort_by_key(BabelAddress::model_id);
    let bad = bias(|i| if i == 1 { 127 } else { 0 });
    for model in [
        bad,
        tied[1].clone(),
        tied[0].clone(),
        bias(|i| if i == b'A' as usize { 127 } else { 0 }),
        tied[0].clone(),
    ] {
        run.add(model, imported("constant")).unwrap();
    }
    assert!(run.add(tied[0].clone(), imported("beyond budget")).is_err());
    let atlas = run.atlas();
    let slot = &atlas.cells[&0];
    assert_eq!(slot.elite_id, tied[0].model_id());
    assert_eq!(
        (
            slot.count,
            slot.improvements,
            slot.tie_replacements,
            slot.first_logit
        ),
        (4, 1, 1, 8)
    );
    let stats = atlas.stats();
    assert_eq!(
        (stats.occupied, stats.coverage, stats.qd_score),
        (2, 0.02, 0.25)
    );
    assert_eq!(stats.mean_elite_quality, Some(0.125));
    assert_eq!(stats.unique_addresses, 4);
    assert_eq!(
        (atlas.work.readouts, atlas.work.duplicate_profiles_reused),
        (32, 1)
    );
    let checkpoint = run.export().unwrap();
    let restored = Run::import(&checkpoint).unwrap();
    assert_eq!(
        restored
            .atlas()
            .model(&tied[0].model_id())
            .unwrap()
            .address
            .as_bytes(),
        tied[0].as_bytes()
    );
    assert_eq!(restored.export().unwrap(), checkpoint);
}

#[test]
fn resume_preserves_selection_and_archived_state_in_every_search_arm() {
    for scope in [Scope::FullModel, Scope::FrozenCore, Scope::OutputOnly] {
        let mask = Mask::new(scope);
        for method in [
            Method::RandomSearch,
            Method::StandardEvolution,
            Method::MapElites,
        ] {
            let limits = Limits {
                lineage_events: 9,
                ..Limits::default()
            };
            let suite = suite(Benchmark::Character);
            let mut first = Run::search(suite, config(method, scope), 129, limits).unwrap();
            for _ in 0..8 {
                assert!(first.step().unwrap());
            }
            let mut second = Run::import(&first.export().unwrap()).unwrap();
            while first.step().unwrap() {}
            while second.step().unwrap() {}
            let compare = |run: &Run| {
                let mut value: Value = serde_json::from_str(&run.export().unwrap()).unwrap();
                for field in ["duration_micros", "transformer_calls", "prompt_bytes"] {
                    value["atlas"]["work"][field] = json!(0);
                }
                value
            };
            assert_eq!(compare(&first), compare(&second));
            assert_eq!(first.atlas().work.logical_calls, 128);
            let expected_transformer = if scope == Scope::OutputOnly { 8 } else { 128 };
            assert_eq!(first.atlas().work.transformer_calls, expected_transformer);
            let root = first.root_address().unwrap();
            for slot in first.atlas().cells.values() {
                let model = first.atlas().model(&slot.elite_id).unwrap();
                assert!(mask.same_frozen(root, &model.address));
            }
        }
    }
}

#[test]
fn mask_applies_the_same_absolute_edit_count_and_projects_random_newcomers() {
    for scope in [Scope::FullModel, Scope::FrozenCore, Scope::OutputOnly] {
        let mask = Mask::new(scope);
        let mut cfg = config(Method::StandardEvolution, scope);
        cfg.initial_population = 1;
        let mut run = Run::search(suite(Benchmark::Character), cfg, 16, Limits::default()).unwrap();
        run.step().unwrap();
        run.step().unwrap();
        let exported: Value = serde_json::from_str(&run.export().unwrap()).unwrap();
        let child = exported["search"]["lineage"][1]["id"].as_str().unwrap();
        let address = &run.atlas().model(child).unwrap().address;
        let root = run.root_address().unwrap();
        assert_eq!(
            address
                .as_bytes()
                .iter()
                .zip(root.as_bytes())
                .filter(|(a, b)| a != b)
                .count(),
            17
        );
        assert!(mask.same_frozen(root, address));

        let cfg = config(Method::RandomSearch, scope);
        let mut random =
            Run::search(suite(Benchmark::Character), cfg, 32, Limits::default()).unwrap();
        while random.step().unwrap() {}
        for cell in random.atlas().cells.values() {
            assert!(mask.same_frozen(
                random.root_address().unwrap(),
                &random.atlas().model(&cell.elite_id).unwrap().address
            ));
        }
    }
}

#[test]
fn invalid_budget_and_inconsistent_archives_are_rejected() {
    let make = |budget, limits| {
        Run::search(
            suite(Benchmark::Character),
            config(Method::MapElites, Scope::FrozenCore),
            budget,
            limits,
        )
    };
    assert!(make(23, Limits::default()).is_err());
    assert!(
        make(
            10_000,
            Limits {
                memory_mib: 4,
                ..Limits::default()
            }
        )
        .is_err()
    );
    assert!(
        make(
            10_000,
            Limits {
                archive_mib: 1,
                ..Limits::default()
            }
        )
        .is_err()
    );

    let mut run = make(64, Limits::default()).unwrap();
    for _ in 0..3 {
        run.step().unwrap();
    }
    let archived: Value = serde_json::from_str(&run.export().unwrap()).unwrap();
    for (pointer, value) in [
        ("/atlas/profile_version", json!("unknown-profile")),
        ("/atlas/work/logical_calls", json!(4000)),
        ("/search/frozen_checksums/0/sha256", json!("forged")),
        ("/search/lineage/0/ordinal", json!(0)),
    ] {
        let mut modified = archived.clone();
        *modified.pointer_mut(pointer).unwrap() = value;
        assert!(Run::import(&modified.to_string()).is_err(), "{pointer}");
    }
}
