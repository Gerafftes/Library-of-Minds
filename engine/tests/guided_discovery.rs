use mind_engine::{
    babel::BabelAddress,
    benchmark::Family,
    evolution::{Archive, Config, Method, Origin, Session},
    guided::{
        Fitness, GuidedConfig, ReferenceOrigin,
        sensitivity::{Intervention, apply},
    },
    research_weights::{
        Distribution, MutationConfig, MutationMethod, generate, mutate, tensor_catalog,
    },
};

fn config() -> Config {
    Config {
        method: Method::AdaptiveEvolution,
        distribution: Distribution::Uniform,
        population: 4,
        parents: 2,
        elites: 1,
        rounds: 2,
        max_calls: 529,
        patience: 0,
        guided: Some(GuidedConfig {
            families: vec![Family::Character, Family::Copy],
            fitness: Fitness::Staged,
            constant_penalty: 0.1,
            reference: None,
        }),
        mutation: MutationConfig {
            max_changes: 12,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn guided_checkpoints_resume_deterministically_under_the_original_budget() {
    let mut uninterrupted = Session::new(config(), vec![]).unwrap();
    for _ in 0..5 {
        uninterrupted.step(12).unwrap();
    }
    let text = uninterrupted.checkpoint(15).unwrap();
    let saved_calls = uninterrupted.progress().work.inference_calls;
    let resumed = Session::resume_checkpoint(&text).unwrap();
    assert_eq!(resumed.progress().work.elapsed_ms, 15);
    assert_eq!(
        resumed
            .progress()
            .work
            .guided
            .as_ref()
            .unwrap()
            .resumed_calls,
        saved_calls
    );
    let finish = |mut run: Session| {
        while !run.stopped() {
            run.step(15).unwrap();
        }
        run.finish("test".into()).unwrap()
    };
    let a = finish(uninterrupted);
    let b = finish(resumed);
    assert_eq!(a.stop_reason, "inference_budget");
    assert!(a.work.inference_calls <= a.config.max_calls);
    let p = a.discovery.as_ref().unwrap();
    assert!(a.config.max_calls - a.work.inference_calls < p.inference_calls);
    assert_eq!(p.per_family.len(), 2);
    assert!(p.per_family.iter().any(|r| r.family == Family::Copy));
    assert!(a.work.guided.as_ref().unwrap().processed_tokens > u64::from(a.work.inference_calls));
    assert_eq!(a.work.inference_calls, b.work.inference_calls);
    assert_eq!(a.winner_hex, b.winner_hex);
    let import = Archive::from_json(&serde_json::to_string(&b).unwrap()).unwrap();
    assert!(import.records.iter().any(|r| matches!(
        r.origin,
        Origin::Mutation {
            adaptive: Some(_),
            ..
        }
    )));
    for (i, (a, r)) in a.records.iter().zip(&import.records).enumerate() {
        assert_eq!(a.id, r.id);
        assert_eq!(a.score.fitness, b.records[i].score.fitness);
        assert!((a.score.fitness.unwrap() - r.score.fitness.unwrap()).abs() < 1e-14);
        assert_eq!(r.id, import.restore(i).unwrap().model_id());
        assert_eq!(
            r.id,
            import.lineage(i).unwrap().restore().unwrap().model_id()
        );
    }
}

#[test]
fn reference_supplied_roots_are_explicit_and_versioned_assessment_is_single_use() {
    let address = generate(Distribution::ArchitectureAware, 98);
    assert!(Session::new(config(), vec![address.clone()]).is_err());
    let mut c = config();
    c.method = Method::ReferenceGuided;
    c.guided.as_mut().unwrap().reference = Some(ReferenceOrigin {
        model_id: address.model_id(),
        fp32_weight_hash: "3".repeat(64),
    });
    c.rounds = 1;
    c.max_calls = 30;
    c.guided.as_mut().unwrap().families = vec![Family::Character];
    assert!(Session::new(c.clone(), vec![BabelAddress::seeded(2, 0)]).is_err());
    let mut run = Session::new(c, vec![address.clone()]).unwrap();
    while !run.stopped() {
        run.step(0).unwrap();
    }
    let mut archive = run.finish("test".into()).unwrap();
    assert_eq!(archive.records[0].id, address.model_id());
    assert!(archive.assess(64, 1).is_err());
    assert!(archive.assess_guided(6300, 16, 1000, false).is_err());
    let assessment = archive.assess_guided(6300, 64, 60, true).unwrap();
    assert_eq!(assessment.results.len(), 3);
    assert!(assessment.results.iter().all(|r| !r.qualified));
    assert!(archive.assess_guided(6300, 64, 60, true).is_err());
    Archive::from_json(&serde_json::to_string(&archive).unwrap()).unwrap();
}

#[test]
fn contiguous_block_and_controlled_interventions_only_change_selected_codes() {
    let parent = generate(Distribution::Uniform, 77);
    let original = parent.to_hex();
    let tensor = &tensor_catalog()[0];
    let cfg = MutationConfig {
        method: MutationMethod::Block,
        tensors: vec![tensor.name.into()],
        rate: 0.02,
        strength: 8,
        max_changes: 12,
    };
    let (a, edits) = mutate(&parent, &cfg, 44).unwrap();
    let (b, repeated) = mutate(&parent, &cfg, 44).unwrap();
    assert_eq!(a, b);
    assert_eq!(edits, repeated);
    assert_eq!(edits.len(), 12);
    assert!(edits.windows(2).all(|p| p[0].index + 1 == p[1].index));
    assert!(
        edits
            .iter()
            .all(|c| c.index < tensor.count && c.before != c.after)
    );
    let (zero, changed) = apply(&parent, "token_embedding", Intervention::Zero, 44, None).unwrap();
    assert_eq!(parent.to_hex(), original);
    assert!(zero.as_bytes()[..tensor.count].iter().all(|&b| b == 0));
    assert_eq!(
        zero.as_bytes()[tensor.count..],
        parent.as_bytes()[tensor.count..]
    );
    assert_eq!(
        changed,
        parent.as_bytes()[..tensor.count]
            .iter()
            .filter(|&&b| b != 0)
            .count()
    );
    assert!(
        apply(
            &parent,
            "token_embedding",
            Intervention::Transplant,
            44,
            None
        )
        .is_err()
    );
    assert_eq!(
        apply(
            &parent,
            "token_embedding",
            Intervention::Transplant,
            44,
            Some(&zero)
        )
        .unwrap()
        .0,
        zero
    );
}
