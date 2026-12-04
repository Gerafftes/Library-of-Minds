use super::*;
use crate::babel::{ADDRESS_BYTES, BabelAddress};

fn numbers(input: &str) -> Vec<i32> {
    input
        .split(|c: char| !c.is_ascii_digit() && c != '-')
        .filter_map(|s| s.parse().ok())
        .collect()
}

fn quoted(input: &str, left: char, right: char) -> &str {
    input
        .split_once(left)
        .unwrap()
        .1
        .split_once(right)
        .unwrap()
        .0
}

// Solve from the visible prompt, independently of the generator's variant or class.
fn solve(task: &Task) -> String {
    let p = task.prompt.as_str();
    match task.family {
        Family::Combined => unreachable!("V1 never generates combined tasks"),
        Family::Character => match task.split {
            Split::Discovery => p.split_whitespace().last().unwrap().trim_end_matches(':'),
            Split::Validation => quoted(p.rsplit_once(';').unwrap().1, '[', ']'),
            Split::HeldOut => p.rsplit('\'').nth(1).unwrap(),
        }
        .into(),
        Family::Pattern => {
            let unit: &str = match task.split {
                Split::Discovery => &p.strip_prefix("Next two: ").unwrap()[..3],
                Split::Validation => p.strip_prefix("Cycle ").unwrap().split_once('/').unwrap().0,
                Split::HeldOut => quoted(p, '\'', '\''),
            };
            assert!(p.contains(&unit.repeat(2)) || p.contains(&format!("{unit}/{unit}")));
            unit[..2].into()
        }
        Family::Sequence => {
            let [a, b, c]: [i32; 3] = numbers(p).try_into().unwrap();
            assert_eq!(b - a, c - b);
            (2 * c - b).to_string()
        }
        Family::Arithmetic => {
            let [a, b]: [i32; 2] = numbers(p).try_into().unwrap();
            if p.contains(" + ") { a + b } else { a - b }.to_string()
        }
        Family::Logic => {
            let expression = match task.split {
                Split::Discovery => p
                    .strip_prefix("Logic T/F: ")
                    .unwrap()
                    .strip_suffix(" = ")
                    .unwrap(),
                Split::Validation => {
                    p.strip_prefix("Evaluate ")
                        .unwrap()
                        .split_once('.')
                        .unwrap()
                        .0
                }
                Split::HeldOut => quoted(p, '[', ']'),
            };
            let mut tokens = expression
                .split(|c: char| !c.is_alphabetic())
                .filter(|s| !s.is_empty());
            let truth = |token| match token {
                "T" => true,
                "F" => false,
                _ => panic!("invalid truth value"),
            };
            let mut result = truth(tokens.next().unwrap());
            while let Some(op) = tokens.next() {
                let operand = truth(tokens.next().unwrap());
                result = match op {
                    "OR" => result || operand,
                    "AND" => result && operand,
                    "EQ" => result == operand,
                    "XOR" => result != operand,
                    _ => panic!("invalid operator"),
                };
            }
            if result { "T" } else { "F" }.into()
        }
        Family::Copy => match task.split {
            Split::Discovery => quoted(p, '[', ']'),
            Split::Validation => quoted(p, '\'', '\''),
            Split::HeldOut => p.split_once(" | ").unwrap().1.split_once('.').unwrap().0,
        }
        .into(),
        Family::Language => if p.contains("I ___") {
            "am"
        } else {
            assert!(
                ["he ___", "she ___", "Sam ___"]
                    .iter()
                    .any(|subject| p.contains(subject))
            );
            "is"
        }
        .into(),
        Family::Instruction => {
            let word = match task.split {
                Split::Discovery => p.split_once(" of ").unwrap().1.trim_end_matches(':'),
                Split::Validation => quoted(p, '[', ']'),
                Split::HeldOut => p.split_once(" in ").unwrap().1.split_once('.').unwrap().0,
            };
            word.chars()
                .nth(numbers(p)[0] as usize - 1)
                .unwrap()
                .to_string()
        }
    }
}

#[test]
fn all_generators_have_unique_balanced_solvable_prompts_and_disjoint_splits() {
    let splits = [Split::Discovery, Split::Validation, Split::HeldOut];
    let mut by_split = BTreeMap::<Split, BTreeSet<String>>::new();
    for seed in [0, u32::MAX] {
        let mut prompts = BTreeSet::new();
        for family in Family::ALL {
            for split in splits {
                let cases = tasks(family, split, seed, MAX_ROUNDS).unwrap();
                let prefix = tasks(family, split, seed, 3).unwrap();
                assert!(cases.starts_with(&prefix));
                assert_ne!(prefix, tasks(family, split, seed ^ 123, 3).unwrap());
                let mut targets = BTreeMap::new();
                for case in &cases {
                    by_split
                        .entry(split)
                        .or_default()
                        .insert(case.prompt.clone());
                    assert!(
                        prompts.insert(case.prompt.clone()),
                        "duplicate {}",
                        case.prompt
                    );
                    assert_eq!(solve(case), case.target, "{}", case.prompt);
                    assert!(case.prompt.len() + case.output_budget() <= crate::CONTEXT_LENGTH);
                    assert!(case.prompt.is_ascii() && case.target.is_ascii());
                    assert_eq!(case.output_budget(), cases[0].output_budget());
                    *targets.entry(&case.target).or_insert(0_u32) += 1;
                }
                assert!(targets.len() >= 2 && targets.values().all(|&count| count == MAX_ROUNDS));
                for (round, group) in cases.chunks_exact(targets.len()).enumerate() {
                    let answers: BTreeSet<_> = group.iter().map(|task| &task.target).collect();
                    assert_eq!(answers.len(), targets.len());
                    assert!(group.iter().all(|task| task.round == round as u32));
                }
            }
        }
    }
    for (i, split) in splits.iter().enumerate() {
        assert!(
            splits[i + 1..]
                .iter()
                .all(|other| by_split[split].is_disjoint(&by_split[other]))
        );
    }
    assert!(tasks(Family::Character, Split::Discovery, 0, 0).is_err());
    assert!(tasks(Family::Character, Split::Discovery, 0, MAX_ROUNDS + 1).is_err());
    assert_eq!(
        inference_budget(&tasks(Family::Character, Split::Discovery, 0, 1).unwrap()),
        2
    );
}

fn observations(tasks: &[Task], output: impl Fn(&Task) -> Vec<u8>) -> Vec<Example> {
    tasks
        .iter()
        .map(|task| {
            let generated = output(task);
            Example {
                task: task.clone(),
                exact_match: generated == task.target.as_bytes(),
                generated,
                mean_log_probability: -1.0,
                mean_output_entropy: 1.0,
                shuffled_target: None,
            }
        })
        .collect()
}

#[test]
fn evidence_requires_independent_complete_suites_and_input_sensitive_answers() {
    assert_eq!(sign_p(1, 1), 0.75);
    assert_eq!(sign_p(2, 1), 0.5);
    let get = |split, seed, rounds| {
        let suite = tasks(Family::Arithmetic, split, seed, rounds).unwrap();
        summarize(
            "oracle",
            observations(&suite, |task| task.target.as_bytes().to_vec()),
            0,
        )
    };
    let discovery = get(Split::Discovery, 1, 16);
    let validation = get(Split::Validation, 2, 16);
    let held = get(Split::HeldOut, 3, 16);
    assert!(!discovery.evidence);
    assert!(confirmed(&validation, &held, 8));
    assert!(!confirmed(&discovery, &held, 1));
    assert!(!confirmed(&validation, &validation, 1));
    assert!(!confirmed(&validation, &get(Split::HeldOut, 3, 2), 1));
    assert!(!confirmed(&validation, &held, 1000));
    let mut other = held.clone();
    other.model_id = "another candidate".into();
    assert!(!confirmed(&validation, &other, 1));
    assert_eq!(held.shuffled_exact_rate, 0.0);
    assert_eq!(held.paired_rounds, 16);
    assert_eq!(held.paired_p_value, 0.5_f64.powi(16));
    assert_eq!(held.constant_exact_rate, 0.1);
    assert!((held.random_exact_rate - 0.1).abs() < 1e-12);
    let suite = tasks(Family::Arithmetic, Split::HeldOut, 3, 16).unwrap();
    let fixed = summarize("always-four", observations(&suite, |_| b"4".to_vec()), 0);
    assert_eq!(fixed.exact_rate, 0.1);
    assert_eq!(fixed.dominant_output_rate, 1.0);
    assert_eq!(fixed.shuffled_exact_rate, fixed.exact_rate);
    assert!(!fixed.evidence);
    let gibberish = summarize(
        "counter",
        observations(&suite, |task| vec![127 + task.round as u8]),
        0,
    );
    assert_eq!(gibberish.exact_rate, 0.0);
    assert!(!gibberish.evidence);
    for (a, b) in held.examples.iter().zip(fixed.examples) {
        assert_ne!(a.shuffled_target.as_ref(), Some(&a.task.target));
        assert_eq!(a.shuffled_target, b.shuffled_target);
    }
    let mut incomplete = held.examples.clone();
    incomplete.pop();
    assert!(!summarize("oracle", incomplete, 0).evidence);
    let mut fabricated = held.examples.clone();
    fabricated[0].task.prompt.push('!');
    assert!(!summarize("oracle", fabricated, 0).evidence);
    let mut duplicates = held.examples.clone();
    duplicates.extend(held.examples);
    assert!(!summarize("oracle", duplicates, 0).evidence);
}

#[test]
fn actual_bias_only_mind_emits_four_and_uniform_mind_has_log_256_entropy() {
    let suite = tasks(Family::Arithmetic, Split::HeldOut, 7, 1).unwrap();
    let mut bytes = vec![0; ADDRESS_BYTES];
    bytes[ADDRESS_BYTES - VOCAB_SIZE + usize::from(b'4')] = 127;
    let mind = BabelMind::new(BabelAddress::from_bytes(&bytes).unwrap());
    let profile = evaluate(&mind, &suite);
    assert_eq!(profile.dominant_output_rate, 1.0);
    assert_eq!(profile.exact_rate, profile.constant_exact_rate);
    assert!(
        profile
            .examples
            .iter()
            .all(|example| example.generated == b"4")
    );
    assert!(!profile.evidence);
    let uniform = BabelMind::new(BabelAddress::zero());
    let profile = evaluate(
        &uniform,
        &tasks(Family::Copy, Split::Discovery, 8, 1).unwrap(),
    );
    assert_eq!(profile.inference_calls, 24);
    assert_eq!(profile.target_bytes, 12);
    assert!(
        profile
            .examples
            .iter()
            .all(|example| example.generated == [0, 0, 0])
    );
    assert_eq!(profile.repetition_rate, 1.0);
    assert!((profile.mean_output_entropy - libm::log(256.0)).abs() < 1e-12);
    assert!((profile.mean_log_probability + libm::log(256.0)).abs() < 1e-12);
}

#[test]
fn confirmatory_character_study_has_power_for_all_thirty_finalists() {
    let oracle = |split, seed, rounds| {
        let suite = tasks(Family::Character, split, seed, rounds).unwrap();
        summarize(
            "oracle",
            observations(&suite, |t| t.target.as_bytes().to_vec()),
            0,
        )
    };
    assert!(!confirmed(
        &oracle(Split::Validation, 31, 16),
        &oracle(Split::HeldOut, 31, 16),
        30
    ));
    assert!(confirmed(
        &oracle(Split::Validation, 41, 32),
        &oracle(Split::HeldOut, 41, 32),
        30
    ));
}
