use mind_engine::babel::{ADDRESS_BYTES, BabelAddress};
use mind_engine::benchmark::Family;
use mind_engine::evolution::{Archive, Config, Method, Origin, Session};
use mind_engine::research_weights::{Distribution, MutationConfig};

fn small(method: Method) -> Config {
    Config {
        method,
        distribution: Distribution::Seeded,
        family: Family::Character,
        population: 4,
        parents: 2,
        elites: 1,
        immigrants: 0.25,
        generations: 6,
        patience: 0,
        max_calls: 48,
        seed: 91,
        benchmark_seed: 7,
        mutation: MutationConfig {
            max_changes: 5,
            ..Default::default()
        },
        ..Default::default()
    }
}
fn completed(config: Config, starts: Vec<BabelAddress>) -> Archive {
    let mut run = Session::new(config, starts).unwrap();
    while !run.stopped() {
        run.step(0).unwrap();
    }
    run.finish("native-test".into()).unwrap()
}
#[test]
fn same_population_and_tie_breaks_replay_every_branch() {
    let root = BabelAddress::from_bytes(&vec![0; ADDRESS_BYTES]).unwrap();
    let a = completed(small(Method::Evolution), vec![root.clone()]);
    let b = completed(small(Method::Evolution), vec![root]);
    assert_eq!(
        serde_json::to_value(&a).unwrap(),
        serde_json::to_value(b).unwrap()
    );
    assert_eq!(a.history.len(), 6);
    let mut saw_child = false;
    for (index, r) in a.records.iter().enumerate() {
        assert_eq!(a.restore(index).unwrap().model_id(), r.id);
        if let Origin::Mutation {
            parent, changes, ..
        } = &r.origin
        {
            saw_child = true;
            let previous = &a.records[*parent];
            assert!(previous.generation < r.generation);
            assert_eq!(r.root, previous.root);
            assert!(!changes.is_empty());
            assert!(changes.len() <= 5);
        }
    }
    assert!(saw_child);
    // Construct two different constant-logit models. Tie must select the lexicographically smaller ID.
    let mut raw = vec![0; ADDRESS_BYTES];
    let x = BabelAddress::from_bytes(&raw).unwrap();
    raw[0] = 1;
    let y = BabelAddress::from_bytes(&raw).unwrap();
    let min_id = x.model_id().min(y.model_id());
    let tie = completed(
        Config {
            max_calls: 4,
            ..small(Method::Evolution)
        },
        vec![x, y],
    );
    assert_eq!(
        tie.records[0].score.mean_log_probability,
        tie.records[1].score.mean_log_probability
    );
    assert_eq!(tie.records[tie.winner.unwrap()].id, min_id);
    assert_eq!(
        a.history.last().unwrap().best,
        a.discovery.unwrap().mean_log_probability
    );
}
#[test]
fn search_cost_counts_cache_elites_and_hard_limits() {
    for method in [
        Method::Random,
        Method::Structured,
        Method::Hill,
        Method::Evolution,
    ] {
        let a = completed(
            Config {
                max_calls: 17,
                generations: 99,
                ..small(method)
            },
            vec![],
        );
        assert_eq!(
            (a.work.models, a.work.inference_calls, a.work.target_bytes),
            (8, 16, 16)
        );
        assert_eq!(a.stop_reason, "inference_budget");
        assert!(a.work.peak_accounted_bytes <= a.config.memory_mib * 1024 * 1024);
    }
    let mut run = Session::new(small(Method::Hill), vec![]).unwrap();
    run.step(0).unwrap();
    run.step(60_000).unwrap();
    assert_eq!(run.progress().work.models, 1);
    assert_eq!(run.progress().stop_reason, Some("time_budget"));
    let mut run = Session::new(small(Method::Hill), vec![]).unwrap();
    run.step(0).unwrap();
    run.stop("user");
    run.step(10).unwrap();
    assert_eq!(run.progress().work.models, 1);
    assert!(
        Session::new(
            Config {
                population: 64,
                parents: 64,
                memory_mib: 4,
                ..small(Method::Evolution)
            },
            vec![]
        )
        .is_err()
    );
    let limited = completed(
        Config {
            method: Method::Hill,
            memory_mib: 4,
            max_calls: 10000,
            generations: 10000,
            ..small(Method::Hill)
        },
        vec![],
    );
    assert_eq!(limited.stop_reason, "memory_budget");
    assert!(limited.work.peak_accounted_bytes <= 4 * 1024 * 1024);
}
#[test]
fn hill_uses_only_incumbent_and_round_trip_checks_mutations() {
    let a = completed(small(Method::Hill), vec![]);
    for (i, r) in a.records.iter().enumerate().skip(1) {
        let Origin::Mutation { parent, .. } = r.origin else {
            panic!("expected a mutation")
        };
        let champion = (0..i)
            .min_by(|&x, &y| {
                a.records[y]
                    .score
                    .mean_log_probability
                    .total_cmp(&a.records[x].score.mean_log_probability)
                    .then(a.records[x].id.cmp(&a.records[y].id))
            })
            .unwrap();
        assert_eq!(parent, champion);
    }
    let mut restored = Archive::from_json(&serde_json::to_string(&a).unwrap()).unwrap();
    assert!(restored.assess(16, 3).is_ok());
    assert!(restored.assess(16, 3).is_err());
    let result = restored.assessment.as_ref().unwrap();
    assert_eq!(result.validation.task_count, 32);
    assert_eq!(result.held_out.model_id, a.records[a.winner.unwrap()].id);
    assert_eq!(a.work.inference_calls, restored.work.inference_calls);
    let mut invalid = serde_json::to_value(&a).unwrap();
    invalid["winner_hex"] = serde_json::json!("00".repeat(ADDRESS_BYTES));
    assert!(Archive::from_json(&invalid.to_string()).is_err());
    let mut other = a.clone();
    if let Origin::Mutation { changes, .. } = &mut other.records[1].origin {
        changes[0].after = changes[0].before;
    }
    assert!(other.restore(1).is_err());
}

#[test]
fn exhausted_sparse_scope_preserves_the_evaluated_incumbent() {
    use mind_engine::research_weights::MutationMethod;
    let archive = completed(
        Config {
            distribution: Distribution::ArchitectureAware,
            mutation: MutationConfig {
                method: MutationMethod::Sparsity,
                tensors: vec!["blocks.layers.0.linear1.bias".into()],
                ..Default::default()
            },
            ..small(Method::Hill)
        },
        vec![],
    );
    assert_eq!(archive.stop_reason, "mutation_exhausted");
    assert_eq!(archive.work.models, 1);
    assert_eq!(
        archive.restore(0).unwrap().to_hex(),
        archive.winner_hex.unwrap()
    );

    let boundary = completed(
        Config {
            population: 2,
            parents: 1,
            elites: 1,
            max_calls: 4,
            ..small(Method::Evolution)
        },
        vec![],
    );
    assert_eq!(boundary.work.cache_hits, 0);
    assert_eq!(boundary.history.len(), 1);
}

#[test]
fn manually_mutated_start_retains_its_full_lineage_in_a_search() {
    use mind_engine::evolution::{ModelLineage, StartingLineage};
    let root = BabelAddress::seeded(71, 0);
    let mut trail = ModelLineage::new(&root);
    let first = trail.append(&root, Default::default(), u64::MAX).unwrap();
    let second = trail.append(&first, Default::default(), 17).unwrap();
    assert_eq!(trail.restore().unwrap(), second);
    let mut run = Session::new(small(Method::Hill), vec![second]).unwrap();
    run.attach_lineages(vec![StartingLineage {
        slot: 0,
        lineage: trail,
    }])
    .unwrap();
    while !run.stopped() {
        run.step(0).unwrap();
    }
    let archive = run.finish("test".into()).unwrap();
    let archive = Archive::from_json(&serde_json::to_string(&archive).unwrap()).unwrap();
    let extended = archive.lineage(1).unwrap();
    assert_eq!(extended.root_id, root.model_id());
    assert_eq!(extended.edges.len(), 3);
    assert_eq!(
        extended.restore().unwrap().model_id(),
        archive.records[1].id
    );
    let mut broken = extended;
    broken.edges[0].seed = "0".into();
    assert!(broken.restore().is_err());
}

#[test]
fn older_v1_assessment_uses_its_recorded_discovery_seed() {
    let mut a = completed(small(Method::Hill), vec![]);
    a.assess(16, 1).unwrap();
    let mut old = serde_json::to_value(&a).unwrap();
    old["assessment"]
        .as_object_mut()
        .unwrap()
        .remove("benchmark_seed");
    let restored = Archive::from_json(&old.to_string()).unwrap();
    assert_eq!(
        restored.assessment.unwrap().benchmark_seed,
        Some(a.config.benchmark_seed)
    );
    old["assessment"]["benchmark_seed"] = serde_json::json!(123);
    assert!(Archive::from_json(&old.to_string()).is_err());
}
