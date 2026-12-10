//! Descriptive weight–score associations within one frozen discovery cohort.

use std::borrow::Borrow;
use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::babel::BabelAddress;
use crate::evolution::{Archive, Origin, Record};
use crate::research_weights::{mutate, statistics};

// Centered online covariance retains small differences between similar model distributions.
#[derive(Default)]
struct Association {
    count: u32,
    mean_x: f64,
    mean_y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
    hit_sum: f64,
    hits: u32,
    miss_sum: f64,
}

impl Association {
    fn add(&mut self, x: f64, y: f64, hit: bool) {
        self.count += 1;
        let dx = x - self.mean_x;
        let dy = y - self.mean_y;
        self.mean_x += dx / f64::from(self.count);
        self.mean_y += dy / f64::from(self.count);
        self.xx += dx * (x - self.mean_x);
        self.yy += dy * (y - self.mean_y);
        self.xy += dx * (y - self.mean_y);
        if hit {
            self.hits += 1;
            self.hit_sum += x;
        } else {
            self.miss_sum += x;
        }
    }

    fn summary(&self) -> Value {
        let denominator = (self.xx * self.yy).sqrt();
        let misses = self.count - self.hits;
        json!({
            "mean": self.mean_x,
            "pearson_with_target_logp": (denominator > 0.0).then(|| self.xy / denominator),
            "mean_any_exact": (self.hits > 0).then(|| self.hit_sum / f64::from(self.hits)),
            "mean_no_exact": (misses > 0).then(|| self.miss_sum / f64::from(misses))
        })
    }
}

#[derive(Clone, Copy)]
enum Action {
    Enter(usize),
    Leave(usize),
    Done,
}

// Indices alone describe the forest. The current address is the only retained weight buffer.
struct LineageWalk {
    first_child: Vec<usize>,
    next_sibling: Vec<usize>,
    action: Action,
    current: Option<BabelAddress>,
    anchor: Option<crate::evolution::Anchor>,
}

impl LineageWalk {
    fn new(records: &[Record]) -> Result<Self, String> {
        let end = records.len();
        // The extra slot links all roots in their original archive order.
        let mut first_child = vec![end; end + 1];
        let mut next_sibling = vec![end; end];
        for (index, record) in records.iter().enumerate().rev() {
            let parent = match record.origin {
                Origin::Mutation { parent, .. } if parent < index => parent,
                Origin::Mutation { .. } => return Err("Broken lineage edge.".into()),
                _ => end,
            };
            next_sibling[index] = first_child[parent];
            first_child[parent] = index;
        }
        let root = first_child[end];
        Ok(Self {
            first_child,
            next_sibling,
            action: if root == end {
                Action::Done
            } else {
                Action::Enter(root)
            },
            current: None,
            anchor: None,
        })
    }

    fn advance(&mut self, archive: &Archive) -> Result<Option<(usize, &BabelAddress)>, String> {
        if self.anchor.is_none() {
            self.anchor = archive
                .config
                .frozen_core
                .as_ref()
                .map(crate::evolution::Anchor::new)
                .transpose()?;
        }
        let end = archive.records.len();
        match self.action {
            Action::Enter(index) => {
                let record = &archive.records[index];
                let address = match &record.origin {
                    Origin::Mutation {
                        seed,
                        changes,
                        adaptive,
                        ..
                    } => {
                        let parent = self.current.as_ref().ok_or("Missing lineage parent.")?;
                        let mutation = archive.config.recorded_mutation()?;
                        let (child, actual) = mutate(
                            parent,
                            adaptive
                                .as_ref()
                                .map_or(mutation.as_ref(), |edit| &edit.mutation),
                            u64::from(*seed),
                        )?;
                        if actual != *changes || child.model_id() != record.id {
                            return Err("Mutation replay mismatch.".into());
                        }
                        child
                    }
                    _ => archive.restore_with_anchor(index, self.anchor.as_ref())?,
                };
                let child = self.first_child[index];
                self.action = if child == end {
                    Action::Leave(index)
                } else {
                    Action::Enter(child)
                };
                Ok(Some((index, self.current.insert(address))))
            }
            Action::Leave(index) => {
                let record = &archive.records[index];
                let parent = if let Origin::Mutation {
                    parent, changes, ..
                } = &record.origin
                {
                    let codes = self
                        .current
                        .as_mut()
                        .expect("entered descendant")
                        .as_mut_bytes();
                    // Enter verified every distinct index and its before/after pair against the seed.
                    for change in changes {
                        debug_assert_eq!(codes[change.index] as i8, change.after);
                        codes[change.index] = change.before as u8;
                    }
                    Some(*parent)
                } else {
                    None
                };
                let sibling = self.next_sibling[index];
                self.action = if sibling != end {
                    Action::Enter(sibling)
                } else {
                    parent.map_or(Action::Done, Action::Leave)
                };
                Ok(None)
            }
            Action::Done => Err("Cohort traversal ended before the final record.".into()),
        }
    }
}

/// Borrow a frozen native archive or take ownership of an imported browser archive.
pub struct Cohort<A> {
    pub(crate) archive: A,
    processed: usize,
    walk: Option<LineageWalk>,
    features: BTreeMap<String, Association>,
}

impl<A: Borrow<Archive>> Cohort<A> {
    pub fn new(archive: A) -> Self {
        Self {
            archive,
            processed: 0,
            walk: None,
            features: BTreeMap::new(),
        }
    }

    /// Process at most `limit` more model identities. Returns true after the final record.
    pub fn step(&mut self, limit: usize) -> Result<bool, String> {
        if limit == 0 {
            return Err("Cohort batch size must be positive.".into());
        }
        let archive = self.archive.borrow();
        let total = archive.records.len();
        if self.processed == total {
            return Ok(true);
        }
        if self.walk.is_none() {
            self.walk = Some(LineageWalk::new(&archive.records)?);
        }
        let walk = self.walk.as_mut().expect("initialized traversal");
        let end = self.processed.saturating_add(limit).min(total);
        // A deep branch can take many ascents. Yield between bounded batches of those, too.
        for _ in 0..limit.saturating_mul(2) {
            if self.processed == end {
                break;
            }
            let Some((index, address)) = walk.advance(archive)? else {
                continue;
            };
            let stats = statistics(address);
            let score = &archive.records[index].score;
            let mut observe = |key: String, value: f64| {
                self.features.entry(key).or_default().add(
                    value,
                    score.mean_log_probability,
                    score.exact_rate > 0.0,
                );
            };
            observe("output_entropy".into(), score.mean_output_entropy);
            let scopes = std::iter::once(("model", &stats.model))
                .chain(stats.tensors.iter().map(|t| (t.info.name, &t.stats)));
            for (name, s) in scopes {
                for (field, value) in [
                    ("mean", s.mean),
                    ("sd", s.std_dev),
                    ("zero", s.zero_fraction),
                    ("boundary", s.boundary_fraction),
                    ("l2", s.l2_norm),
                ] {
                    observe(format!("{name}/{field}"), value);
                }
            }
            self.processed += 1;
        }
        let done = self.processed == total;
        if done {
            self.walk = None;
        }
        Ok(done)
    }

    pub fn summary(&self) -> Value {
        Value::Object(
            self.features
                .iter()
                .map(|(key, a)| (key.clone(), a.summary()))
                .collect(),
        )
    }
}

pub fn describe(archive: &Archive) -> Result<Value, String> {
    let mut cohort = Cohort::new(archive);
    cohort.step(usize::MAX)?;
    Ok(cohort.summary())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evolution::{Config, Method, Session};
    use crate::research_weights::MutationConfig;

    fn add_child(
        archive: &mut Archive,
        parent: &BabelAddress,
        parent_index: usize,
    ) -> BabelAddress {
        let seed = archive.records.len() as u32;
        let (child, changes) = mutate(parent, &archive.config.mutation, u64::from(seed)).unwrap();
        let previous = &archive.records[parent_index];
        archive.records.push(Record {
            id: child.model_id(),
            generation: previous.generation + 1,
            root: previous.root,
            origin: Origin::Mutation {
                adaptive: None,
                parent: parent_index,
                seed,
                changes,
            },
            score: previous.score.clone(),
        });
        child
    }

    fn branching_archive() -> Archive {
        let root = BabelAddress::zero();
        let config = Config {
            method: Method::Hill,
            mutation: MutationConfig {
                rate: 1.0,
                tensors: vec!["byte_head.bias".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let mut session = Session::new(config, vec![root.clone()]).unwrap();
        session.step(0).unwrap();
        session.stop("test fixture");
        let mut archive = session.finish("cohort test".into()).unwrap();

        let mut left = add_child(&mut archive, &root, 0);
        let right = add_child(&mut archive, &root, 0);
        let mut parent = 1;
        for index in 3..=48 {
            left = add_child(&mut archive, &left, parent);
            parent = index;
        }
        add_child(&mut archive, &right, 2);
        archive
    }

    #[test]
    fn each_branch_edge_is_verified_once_and_reversed_before_visiting_a_sibling() {
        let mut archive = branching_archive();
        let old_replay_count: u32 = archive.records.iter().map(|record| record.generation).sum();
        assert_eq!(old_replay_count, 1131);
        let mut walk = LineageWalk::new(&archive.records).unwrap();
        let mut visited = Vec::new();
        let mut reversals = 0;
        while !matches!(walk.action, Action::Done) {
            if let Action::Leave(i) = walk.action
                && matches!(archive.records[i].origin, Origin::Mutation { .. })
            {
                reversals += 1;
            }
            if let Some((index, address)) = walk.advance(&archive).unwrap() {
                assert_eq!(address.model_id(), archive.records[index].id);
                visited.push(index);
                if let Origin::Mutation { seed, .. } = &mut archive.records[index].origin {
                    // Replaying this already-verified ancestor again would now fail.
                    *seed ^= u32::MAX;
                }
            }
        }
        let order: Vec<_> = [0, 1].into_iter().chain(3..=48).chain([2, 49]).collect();
        assert_eq!(visited, order);
        assert_eq!(visited.len() - 1, 49);
        assert_eq!(reversals, 49);
        assert_eq!(walk.current.unwrap(), BabelAddress::zero());
    }

    #[test]
    fn bounded_steps_match_every_reconstructed_address_and_reject_a_forged_edge() {
        let mut archive = branching_archive();
        let expected = (0..archive.records.len())
            .map(|i| {
                let address = archive.restore(i).unwrap();
                statistics(&address).model.l2_norm
            })
            .sum::<f64>()
            / archive.records.len() as f64;
        let mut cohort = Cohort::new(&archive);
        let mut calls = 0;
        loop {
            let before = cohort.processed;
            calls += 1;
            let done = cohort.step(1).unwrap();
            assert!(cohort.processed - before <= 1);
            if done {
                break;
            }
        }
        assert!(calls <= 2 * archive.records.len());
        let mean = cohort.summary()["model/l2"]["mean"].as_f64().unwrap();
        assert!((mean - expected).abs() < 1e-12);
        assert_eq!(cohort.summary(), describe(&archive).unwrap());

        if let Origin::Mutation { changes, .. } = &mut archive.records[2].origin {
            changes[0].before = changes[0].after;
        }
        assert!(describe(&archive).unwrap_err().contains("replay mismatch"));
    }
}
