//! Native matched neighborhoods for Experiments R and S.

use mind_engine::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use mind_engine::behavior::{self, Profile};
use mind_engine::benchmark::Split;
use mind_engine::benchmark::retrieval::{Bank, fitness, preflight};
use mind_engine::guided::{
    frozen_core::{Benchmark, Condition, Suite},
    parameter_mask::{Mask, Scope},
    sensitivity::{self, Intervention},
};
use mind_engine::research_weights::{
    Change, Distribution, MutationConfig, ProjectionAudit, generate, landscape::Geometry,
    mutate_audited, tensor_catalog,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{error::Error, fs};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const GROUPS: [&str; 6] = [
    "untrained",
    "random_winner",
    "evolution",
    "map_elites",
    "frozen_core",
    "full_training",
];
const SCREEN: [(usize, u8); 12] = [
    (1, 8),
    (17, 8),
    (108, 8),
    (512, 8),
    (1024, 8),
    (5414, 8),
    (108, 1),
    (108, 4),
    (108, 16),
    (108, 32),
    (1, 1),
    (5414, 32),
];

#[derive(Deserialize)]
struct Parent {
    name: String,
    group: String,
    model_id: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
struct Scale {
    count: usize,
    strength: u8,
}

#[derive(Deserialize)]
struct Selection {
    local: Scale,
    intermediate: Scale,
    jump: Scale,
}

impl Selection {
    fn scales(&self) -> Result<[(&str, Scale); 3]> {
        let valid = |scale: Scale, options: &[(usize, u8)]| {
            options.contains(&(scale.count, scale.strength))
        };
        if !valid(self.local, &[(17, 8)])
            || !valid(
                self.intermediate,
                &[(108, 4), (108, 8), (108, 16), (512, 8)],
            )
            || !valid(self.jump, &[(1024, 8), (5414, 8), (5414, 32)])
        {
            return Err("Confirmation settings must come from the frozen screening plan.".into());
        }
        Ok([
            ("local", self.local),
            ("intermediate", self.intermediate),
            ("jump", self.jump),
        ])
    }
}

struct Banks {
    discovery: Bank,
    validation: Bank,
    atlas: mind_engine::guided::frozen_core::Bank,
}

#[derive(Serialize)]
struct Scores {
    combined: f64,
    raw_exact: f64,
    correct_reactions: f64,
    outputs: Vec<u8>,
}

#[derive(Serialize)]
struct Atlas {
    cell: usize,
    diversity: f64,
    correct_reactions: f64,
    input_sensitivity: f64,
}

#[derive(Serialize)]
struct Observation {
    discovery: Scores,
    validation: Scores,
    atlas: Atlas,
}

impl Banks {
    fn new() -> Result<Self> {
        let benchmark = Benchmark::Character;
        Ok(Self {
            discovery: Bank::discovery(benchmark, preflight::DISCOVERY_SEED),
            validation: Bank::validation_prefix(benchmark, preflight::VALIDATION_SEED, 64)?,
            atlas: Suite {
                benchmark,
                split: Split::Discovery,
                condition: Condition::Base,
                seed: 7311,
                rounds: 12,
            }
            .behavior_bank()?,
        })
    }

    fn measure(&self, address: BabelAddress) -> Result<Observation> {
        let mind = BabelMind::new(address);
        let score = |bank| {
            let (scores, outputs) = fitness::evaluate(bank, &mind);
            Scores {
                combined: scores.combined,
                raw_exact: scores.raw_exact,
                correct_reactions: scores.correct_reaction_rate,
                outputs,
            }
        };
        let atlas = Profile::evaluate(&self.atlas, &mind);
        Ok(Observation {
            discovery: score(&self.discovery),
            validation: score(&self.validation),
            atlas: Atlas {
                cell: behavior::cell_index(atlas.output_diversity, atlas.correct_reaction_rate)?,
                diversity: atlas.output_diversity,
                correct_reactions: atlas.correct_reaction_rate,
                input_sensitivity: atlas.input_sensitivity,
            },
        })
    }
}

struct Neighborhood<'a> {
    slot: usize,
    parent: &'a Parent,
    address: &'a BabelAddress,
    geometry: Geometry<'a>,
    banks: &'a Banks,
    baseline: Observation,
}

fn emit(value: &Value) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn mutation(scale: Scale, mutable: usize, tensors: Vec<String>) -> MutationConfig {
    MutationConfig {
        rate: scale.count as f64 / mutable as f64,
        strength: scale.strength,
        max_changes: scale.count,
        tensors,
        ..MutationConfig::default()
    }
}

impl Neighborhood<'_> {
    fn seed(&self, offset: u64, setting: usize, repeat: usize) -> u64 {
        75000000 + 100000 * self.slot as u64 + offset + 100 * setting as u64 + repeat as u64
    }

    fn probe(
        &self,
        phase: &str,
        address: BabelAddress,
        settings: Value,
        audit: Option<ProjectionAudit>,
    ) -> Result<()> {
        let reused = &address == self.address;
        let identity = address.model_id();
        let distance = self.geometry.distances(&address);
        let result = if reused {
            None
        } else {
            Some(self.banks.measure(address)?)
        };
        let child = result.as_ref().unwrap_or(&self.baseline);
        let flips = |left: &Scores, right: &Scores| {
            left.outputs
                .iter()
                .zip(&right.outputs)
                .filter(|(a, b)| a != b)
                .count()
        };
        let validation_flips = flips(&child.validation, &self.baseline.validation);
        emit(&json!({
            "type": "child", "phase":phase, "parent_slot":self.slot, "parent":self.parent.name,
            "parent_id":self.parent.model_id, "group":self.parent.group, "child_id":identity,
            "settings":settings, "audit":audit, "distance":distance, "observation":child,
            "discovery_flips":flips(&child.discovery, &self.baseline.discovery),
            "functional_distance":validation_flips as f64 / child.validation.outputs.len() as f64,
            "inference_reused":reused,
        }))
    }

    fn screen(&self) -> Result<()> {
        for (setting, (count, strength)) in SCREEN.into_iter().enumerate() {
            let config = mutation(Scale { count, strength }, ADDRESS_BYTES, vec![]);
            for repeat in 0..8 {
                let seed = self.seed(0, setting, repeat);
                let (child, changes, audit) = mutate_audited(self.address, &config, seed)?;
                assert_eq!(changes.len(), count);
                self.probe(
                    "screen",
                    child,
                    json!({"seed":seed,"repeat":repeat,"count":count,
                    "strength":strength}),
                    Some(audit),
                )?;
            }
        }
        Ok(())
    }

    fn confirm(&self, selection: &Selection) -> Result<()> {
        for (setting, (role, scale)) in selection.scales()?.into_iter().enumerate() {
            for repeat in 0..6 {
                let seed = self.seed(10000, setting, repeat);
                let mutate_scope = |count, size, names| {
                    let config = mutation(
                        Scale {
                            count,
                            strength: scale.strength,
                        },
                        size,
                        names,
                    );
                    mutate_audited(self.address, &config, seed)
                };
                let (full, _, audit) = mutate_scope(scale.count, ADDRESS_BYTES, vec![])?;
                let target = self.geometry.distances(&full).tensor_normalized_rms;
                let settings = |scope: Scope, mode: &str, planned: f64, requested: usize| {
                    json!({
                        "role":role, "seed":seed,"repeat":repeat,"count":scale.count,"strength":scale.strength,
                        "scope":scope,"mode":mode,"planned_sites":planned,"requested_sites":requested,
                        "target_norm":target,
                    })
                };
                self.probe(
                    "confirmation",
                    full,
                    settings(
                        Scope::FullModel,
                        "absolute",
                        scale.count as f64,
                        scale.count,
                    ),
                    Some(audit),
                )?;
                for scope in [Scope::FrozenCore, Scope::OutputOnly] {
                    let mask = Mask::new(scope);
                    let description = mask.description();
                    let size = description.mutable_parameters;
                    let names = description.mutable_tensors;
                    let (absolute, direction, audit) =
                        mutate_scope(scale.count, size, names.clone())?;
                    assert!(mask.same_frozen(self.address, &absolute));
                    self.probe(
                        "confirmation",
                        absolute,
                        settings(scope, "absolute", scale.count as f64, scale.count),
                        Some(audit),
                    )?;
                    let nominal = scale.count as f64 * size as f64 / ADDRESS_BYTES as f64;
                    let count = (nominal.round() as usize).max(1);
                    let (relative, _, audit) = mutate_scope(count, size, names)?;
                    assert!(mask.same_frozen(self.address, &relative));
                    self.probe(
                        "confirmation",
                        relative,
                        settings(scope, "relative", nominal, count),
                        Some(audit),
                    )?;
                    let normalized = self.geometry.match_norm(&direction, target)?;
                    assert!(mask.same_frozen(self.address, &normalized.address));
                    let mut details =
                        settings(scope, "normalized", scale.count as f64, scale.count);
                    let residual = self
                        .geometry
                        .distances(&normalized.address)
                        .tensor_normalized_rms
                        / target
                        - 1.0;
                    details["gain"] = json!(normalized.gain);
                    details["max_norm"] = json!(normalized.max_norm);
                    details["relative_residual"] = json!(residual);
                    details["norm_matched"] = json!(residual.abs() <= 0.02);
                    self.probe(
                        "confirmation",
                        normalized.address,
                        details,
                        Some(normalized.audit),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn layers(&self) -> Result<()> {
        for (slot, &group) in sensitivity::GROUPS[..7].iter().enumerate() {
            let names = sensitivity::tensor_names(group)?;
            let scoped = |name| names.iter().any(|entry| entry == name);
            let size: usize = tensor_catalog()
                .iter()
                .filter(|t| scoped(t.name))
                .map(|t| t.count)
                .sum();
            let config = mutation(
                Scale {
                    count: 108,
                    strength: 8,
                },
                size,
                names.clone(),
            );
            let verify_scope = |child: &BabelAddress| {
                assert!(
                    tensor_catalog()
                        .iter()
                        .filter(|t| !scoped(t.name))
                        .all(|t| {
                            let range = t.start..t.start + t.count;
                            child.as_bytes()[range.clone()] == self.address.as_bytes()[range]
                        })
                );
            };
            for repeat in 0..4 {
                let seed = self.seed(20000, slot, repeat);
                let (child, _, audit) = mutate_audited(self.address, &config, seed)?;
                verify_scope(&child);
                self.probe(
                    "tensor",
                    child,
                    json!({"tensor_group":group,"operator":"mutate","seed":seed,
                    "repeat":repeat,"scope_sites":size,"count":108,"strength":8}),
                    Some(audit),
                )?;
                let seed = seed + 50;
                let donor = generate(Distribution::LayerSpecific, seed);
                let (child, _) = sensitivity::apply(
                    self.address,
                    group,
                    Intervention::Transplant,
                    seed,
                    Some(&donor),
                )?;
                verify_scope(&child);
                self.probe(
                    "tensor",
                    child,
                    json!({"tensor_group":group,"operator":"reset","seed":seed,
                    "repeat":repeat,"scope_sites":size}),
                    None,
                )?;
            }
            let (child, _) = sensitivity::apply(self.address, group, Intervention::Zero, 0, None)?;
            verify_scope(&child);
            self.probe(
                "tensor",
                child,
                json!({"tensor_group":group,"operator":"zero",
                "scope_sites":size}),
                None,
            )?;
        }
        Ok(())
    }

    fn slices(&self) -> Result<()> {
        let mut axes = [Vec::new(), Vec::new()];
        for (axis, group) in ["attention", "output_head"].into_iter().enumerate() {
            let names = sensitivity::tensor_names(group)?;
            let size = tensor_catalog()
                .iter()
                .filter(|t| names.iter().any(|name| name == t.name))
                .map(|t| t.count)
                .sum();
            let config = mutation(
                Scale {
                    count: 512,
                    strength: 8,
                },
                size,
                names,
            );
            let (_, changes, _) = mutate_audited(self.address, &config, self.seed(30000, 0, axis))?;
            axes[axis] = changes;
        }
        assert!(axes[0].iter().all(|change| {
            axes[1]
                .binary_search_by_key(&change.index, |other| other.index)
                .is_err()
        }));
        for x in -3..=3 {
            for y in -3..=3 {
                let mut bytes = self.address.as_bytes().to_vec();
                let mut audit = ProjectionAudit::default();
                for (axis, coefficient) in axes.iter().zip([x, y]) {
                    for &Change {
                        index,
                        before,
                        after,
                    } in axis
                    {
                        let step = coefficient * (i16::from(after) - i16::from(before));
                        let intended = i16::from(before) + step;
                        let bounded = intended.clamp(-128, 127);
                        bytes[index] = bounded as i8 as u8;
                        audit.requested_q8_l1 += f64::from(step.unsigned_abs());
                        audit.clipped_sites += usize::from(intended != bounded);
                    }
                }
                self.probe(
                    "slice",
                    BabelAddress::from_bytes(&bytes)?,
                    json!({"x":x,"y":y,"attention_seed":self.seed(30000,0,0),
                        "output_head_seed":self.seed(30000,0,1)}),
                    Some(audit),
                )?;
            }
        }
        Ok(())
    }
}

fn run(manifest: &Path, selection: Option<&Path>, workers: usize) -> Result<()> {
    if !(1..=8).contains(&workers) {
        return Err("Choose one to eight workers.".into());
    }
    let raw = fs::read(manifest)?;
    let data: Value = serde_json::from_slice(&raw)?;
    let entries: Vec<Parent> = serde_json::from_value(data["models"].clone())?;
    if entries.len() != 18
        || entries
            .iter()
            .zip(GROUPS.into_iter().flat_map(|g| [g; 3]))
            .any(|(parent, group)| {
                parent.group != group
                    || parent.name.is_empty()
                    || !parent
                        .name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
            })
    {
        return Err(
            "Use the frozen landscape panel with three safe names per group in plan order.".into(),
        );
    }
    let selection_data = selection.map(fs::read).transpose()?;
    let selection: Option<Selection> = selection_data
        .as_ref()
        .map(|bytes| serde_json::from_slice(bytes))
        .transpose()?;
    let banks = Banks::new()?;
    emit(&json!({
        "type":"header","version":"phase-7.4-landscape-v1","stage":if selection.is_some() {"main"} else {"screen"},
        "cohort_sha256":format!("{:x}", Sha256::digest(&raw)),
        "selection_sha256":selection_data.as_ref().map(|bytes| format!("{:x}",Sha256::digest(bytes))),
        "fitness_version":fitness::VERSION,"bank_version":mind_engine::benchmark::retrieval::VERSION,
        "atlas_profile":behavior::PROFILE_VERSION,"atlas_seed":7311,
        "discovery_rows":banks.discovery.rows().count(),"validation_rows":banks.validation.rows().count(),
        "atlas_rows":banks.atlas.tasks.len(),
    }))?;
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers).map(|_| scope.spawn(|| -> Result<()> {
            let models = manifest.parent().unwrap().join("models");
            loop {
                let slot = next.fetch_add(1, Ordering::Relaxed);
                let Some(parent) = entries.get(slot) else { break };
                let address = BabelAddress::from_file(&fs::read(models.join(format!("{}.babel", parent.name)))?)?;
                if address.model_id() != parent.model_id {
                    return Err(format!("Q8 identity mismatch for {}.", parent.name).into());
                }
                let neighborhood = Neighborhood { slot, parent, address:&address,
                    geometry:Geometry::new(&address), banks:&banks, baseline:banks.measure(address.clone())? };
                emit(&json!({"type":"parent","parent_slot":slot,"parent":parent.name,"parent_id":parent.model_id,
                    "group":parent.group,"observation":neighborhood.baseline}))?;
                if let Some(selection) = &selection {
                    neighborhood.confirm(selection)?;
                    neighborhood.layers()?;
                    if slot.is_multiple_of(3) {
                        neighborhood.slices()?;
                    }
                } else {
                    neighborhood.screen()?;
                }
            }
            Ok(())
        })).collect();
        for handle in handles {
            handle.join().map_err(|_| "Landscape worker panicked.")??;
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, manifest, workers] if cmd == "screen" => {
            run(Path::new(manifest), None, workers.parse()?)
        }
        [cmd, manifest, selection, workers] if cmd == "main" => run(
            Path::new(manifest),
            Some(Path::new(selection)),
            workers.parse()?,
        ),
        _ => Err("Use screen MANIFEST WORKERS or main MANIFEST SELECTION WORKERS.".into()),
    }
}
