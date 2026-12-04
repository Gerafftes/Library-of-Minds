use mind_engine::babel::{ADDRESS_BYTES, BabelAddress};
use mind_engine::benchmark::{Split, tasks};
use mind_engine::evolution::{Config, Session};
use mind_engine::research_cohort::{Cohort, describe};

#[test]
fn chunked_associations_preserve_hit_groups_and_match_the_full_study() {
    let config = Config {
        population: 2,
        parents: 1,
        elites: 0,
        generations: 1,
        ..Default::default()
    };
    let suite = tasks(
        config.family,
        Split::Discovery,
        config.benchmark_seed,
        config.rounds,
    )
    .unwrap();
    let mut codes = vec![0; ADDRESS_BYTES];
    let no_hit = BabelAddress::from_bytes(&codes).unwrap();
    // The biased model emits one balanced target for every prompt, producing one exact hit.
    let target_byte = suite[0].target.as_bytes()[0] as usize;
    codes[ADDRESS_BYTES - 256 + target_byte] = 64;
    let one_hit = BabelAddress::from_bytes(&codes).unwrap();
    let mut session = Session::new(config, vec![no_hit, one_hit]).unwrap();
    while !session.stopped() {
        session.step(0).unwrap();
    }
    let archive = session.finish("cohort test".into()).unwrap();
    assert_eq!(archive.records.len(), 2);
    assert_eq!(archive.records[0].score.exact_rate, 0.0);
    assert_eq!(
        archive.records[1].score.exact_rate,
        archive.records[1].score.constant_exact_rate
    );

    let mut chunked = Cohort::new(&archive);
    assert!(chunked.step(0).is_err());
    assert!(!chunked.step(1).unwrap());
    let partial = chunked.summary();
    assert!(partial["byte_head.bias/l2"]["mean_any_exact"].is_null());
    assert!(chunked.step(1).unwrap());
    let result = chunked.summary();
    assert!(chunked.step(8).unwrap());
    assert_eq!(result, chunked.summary());
    assert_eq!(result, describe(&archive).unwrap());
    assert_eq!(result.as_object().unwrap().len(), 156);
    let feature = &result["byte_head.bias/l2"];
    assert_eq!(feature["mean"], 0.125);
    assert_eq!(feature["mean_any_exact"], 0.25);
    assert_eq!(feature["mean_no_exact"], 0.0);
    assert!((feature["pearson_with_target_logp"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!(result["token_embedding.weight/mean"]["pearson_with_target_logp"].is_null());
}
