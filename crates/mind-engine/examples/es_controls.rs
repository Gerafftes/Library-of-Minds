//! Execute the frozen FP32 ES controls and emit independent-replay evidence.

use mind_engine::PARAMETER_COUNT;
use mind_engine::evolution::es::{Config, Engine, LayerScale, NOISE_VERSION, Variant};
use mind_engine::guided::parameter_mask::{Mask, Scope};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{self, Write};
use std::sync::Mutex;

const PLAN: &str = include_str!("../../../docs/results/phase7-4/es-controls/plan.json");
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Optimizer {
    initial: Vec<f32>,
    learning_rate: f32,
    rank_learning_rate: f32,
    layer_scales: Box<[LayerScale]>,
}

#[derive(Deserialize)]
struct Quadratic {
    #[serde(flatten)]
    optimizer: Optimizer,
    target: Vec<f32>,
    final_mse_max: f64,
    final_fraction_of_initial_max: f64,
}

#[derive(Deserialize)]
struct FeatureLayout {
    tangent_shift_train: f64,
    tangent_shift_test: f64,
    tangent_step: f64,
    margin_train_base: f64,
    margin_test_base: f64,
    margin_step: f64,
    margin_cycle: usize,
    center_x: f64,
    center_y: f64,
    tangent_x: f64,
    signed_y: f64,
}

#[derive(Deserialize)]
struct Linear {
    #[serde(flatten)]
    optimizer: Optimizer,
    pairs_per_split: usize,
    feature_layout: FeatureLayout,
    test_accuracy_min: f64,
    test_loss_max: f64,
}

#[derive(Deserialize)]
struct Fixture {
    seed: u64,
    completed_iterations: u64,
    center: Vec<f32>,
    population: usize,
    sigma: f32,
    learning_rate: f32,
    layer_scales: Box<[LayerScale]>,
    bucket_scale: f64,
    constant_reward: f64,
}

#[derive(Deserialize)]
struct Plan {
    version: String,
    seeds: Vec<u64>,
    population: usize,
    iterations: usize,
    sigma: f32,
    workers: usize,
    memory_budget_bytes: usize,
    variants: Vec<String>,
    quadratic: Quadratic,
    linear: Linear,
    fixture: Fixture,
    masked_sentinels: [f32; 2],
}

fn emit(value: &impl Serialize) -> Result<()> {
    let mut stream = io::stdout().lock();
    serde_json::to_writer(&mut stream, value)?;
    stream.write_all(b"\n")?;
    Ok(())
}

fn setup(
    name: &str,
    values: &[f32],
    scales: &[LayerScale],
    sentinels: [f32; 2],
) -> Result<(Variant, Vec<f32>)> {
    let variant = match name {
        "basic" => Variant::Basic,
        "antithetic" => Variant::Antithetic,
        "rank_based" => Variant::RankBased,
        "layer_scaled" => Variant::LayerScaled {
            layers: scales.into(),
        },
        "masked" => {
            let dimension = values.len() + 2;
            let mut center = Vec::with_capacity(dimension);
            center.push(sentinels[0]);
            center.extend_from_slice(values);
            center.push(sentinels[1]);
            return Ok((
                Variant::Masked {
                    dimension,
                    editable: std::iter::once(1..dimension - 1).collect(),
                },
                center,
            ));
        }
        _ => return Err(format!("Unknown ES control variant {name}.").into()),
    };
    Ok((variant, values.to_vec()))
}

fn active<'a>(name: &str, center: &'a [f32]) -> &'a [f32] {
    if name == "masked" {
        &center[1..center.len() - 1]
    } else {
        center
    }
}

fn check_sentinels(name: &str, center: &[f32], sentinels: [f32; 2]) {
    if name == "masked" {
        assert_eq!(center[0].to_bits(), sentinels[0].to_bits());
        assert_eq!(center[center.len() - 1].to_bits(), sentinels[1].to_bits());
    }
}

fn mse(center: &[f32], target: &[f32]) -> f64 {
    center
        .iter()
        .zip(target)
        .map(|(&w, &goal)| (f64::from(w) - f64::from(goal)).powi(2))
        .sum::<f64>()
        / target.len() as f64
}

struct Point {
    x: f64,
    y: f64,
    label: f64,
}

impl Linear {
    fn points(&self, train: bool) -> Vec<Point> {
        let layout = &self.feature_layout;
        let (shift, margin_start) = if train {
            (layout.tangent_shift_train, layout.margin_train_base)
        } else {
            (layout.tangent_shift_test, layout.margin_test_base)
        };
        (0..self.pairs_per_split)
            .flat_map(|i| {
                let tangent =
                    (i as f64 - self.pairs_per_split as f64 / 2.0) * layout.tangent_step + shift;
                let margin = margin_start + (i % layout.margin_cycle) as f64 * layout.margin_step;
                [-1.0, 1.0].map(|label| Point {
                    x: layout.center_x + label * margin + layout.tangent_x * tangent,
                    y: layout.center_y + layout.signed_y * label * margin + tangent,
                    label,
                })
            })
            .collect()
    }
}

fn classification(center: &[f32], points: &[Point]) -> (f64, f64) {
    let mut loss = 0.0;
    let mut correct = 0;
    for point in points {
        let logit =
            f64::from(center[0]) * point.x + f64::from(center[1]) * point.y + f64::from(center[2]);
        let wrong_margin = -point.label * logit;
        loss += wrong_margin.max(0.0) + libm::log1p(libm::exp(-wrong_margin.abs()));
        correct += usize::from((logit >= 0.0) == (point.label > 0.0));
    }
    (
        loss / points.len() as f64,
        correct as f64 / points.len() as f64,
    )
}

#[derive(Serialize)]
struct Seed {
    seed: String,
    negate: bool,
}

fn seeds(engine: &Engine, population: usize) -> Result<Vec<Seed>> {
    (0..population)
        .map(|index| {
            let draw = engine.perturbation(index)?;
            Ok(Seed {
                seed: draw.seed.to_string(),
                negate: draw.negate,
            })
        })
        .collect()
}

fn fixture(plan: &Plan, name: &str, constant: bool) -> Result<()> {
    let f = &plan.fixture;
    let (variant, initial) = setup(name, &f.center, &f.layer_scales, plan.masked_sentinels)?;
    let config = Config {
        variant,
        seed: f.seed,
        population: f.population,
        sigma: f.sigma,
        learning_rate: f.learning_rate,
        workers: 1,
        memory_budget_bytes: plan.memory_budget_bytes,
    };
    let mut es = Engine::resume(
        config.clone(),
        initial.clone().into_boxed_slice(),
        f.completed_iterations,
    )?;
    let generated = Mutex::new(Vec::new());
    let draws = seeds(&es, config.population)?;
    let report = es.step(|w| {
        generated.lock().unwrap().push(w.to_vec());
        if constant {
            f.constant_reward
        } else {
            let v = active(name, w);
            (f.bucket_scale * (f64::from(v[0]) + 0.25 * f64::from(v[1]) - 0.125 * f64::from(v[2])))
                .floor()
        }
    })?;
    check_sentinels(name, es.center(), plan.masked_sentinels);
    if constant {
        assert!(
            es.center()
                .iter()
                .zip(&initial)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    emit(&json!({
        "type":"fixture","variant":name,"reward":if constant {"constant"} else {"bucketed"},
        "initial":initial,"initial_iteration":f.completed_iterations,"config":config,
        "seeds":draws,"candidates":generated.into_inner().unwrap(),"rewards":es.rewards(),
        "center":es.center(),"report":report,"memory_bytes":es.memory_bytes(),
    }))
}

#[derive(Clone, Copy, Serialize)]
#[serde(untagged)]
enum Metrics {
    Quadratic { mse: f64 },
    Linear { test_accuracy: f64, test_loss: f64 },
}

fn control(plan: &Plan, name: &str, seed: u64, linear: bool) -> Result<bool> {
    let opt = if linear {
        &plan.linear.optimizer
    } else {
        &plan.quadratic.optimizer
    };
    let (variant, initial) = setup(name, &opt.initial, &opt.layer_scales, plan.masked_sentinels)?;
    let config = Config {
        variant,
        seed,
        population: plan.population,
        sigma: plan.sigma,
        workers: plan.workers,
        memory_budget_bytes: plan.memory_budget_bytes,
        learning_rate: if name == "rank_based" {
            opt.rank_learning_rate
        } else {
            opt.learning_rate
        },
    };
    let mut es = Engine::new(config.clone(), initial.clone().into_boxed_slice())?;
    let train = if linear {
        plan.linear.points(true)
    } else {
        vec![]
    };
    let test = if linear {
        plan.linear.points(false)
    } else {
        vec![]
    };
    let evaluate = |w: &[f32]| {
        let w = active(name, w);
        if linear {
            -classification(w, &train).0
        } else {
            -mse(w, &plan.quadratic.target)
        }
    };
    let measure = |w: &[f32]| {
        let w = active(name, w);
        if linear {
            let (test_loss, test_accuracy) = classification(w, &test);
            Metrics::Linear {
                test_accuracy,
                test_loss,
            }
        } else {
            Metrics::Quadratic {
                mse: mse(w, &plan.quadratic.target),
            }
        }
    };
    let initial_metrics = measure(es.center());
    let mut trace = Vec::with_capacity(plan.iterations);
    for _ in 0..plan.iterations {
        let draws = seeds(&es, config.population)?;
        let report = es.step(evaluate)?;
        check_sentinels(name, es.center(), plan.masked_sentinels);
        trace.push(
            json!({"report":report, "seeds":draws, "rewards":es.rewards(),
            "center":es.center(), "metrics":measure(es.center())}),
        );
    }
    let final_metrics = measure(es.center());
    let passed = match (initial_metrics, final_metrics) {
        (Metrics::Quadratic { mse: start }, Metrics::Quadratic { mse: end }) => {
            end <= plan.quadratic.final_mse_max
                && end <= start * plan.quadratic.final_fraction_of_initial_max
        }
        (
            _,
            Metrics::Linear {
                test_accuracy,
                test_loss,
            },
        ) => {
            test_accuracy >= plan.linear.test_accuracy_min && test_loss <= plan.linear.test_loss_max
        }
        _ => unreachable!("one control retains one metric type"),
    };
    emit(
        &json!({"type":"control","variant":name,"problem":if linear {"linear"} else {"quadratic"},
            "config":config, "initial":initial,"initial_metrics":initial_metrics,
            "final_metrics":final_metrics,"trace":trace,"passed":passed,"memory_bytes":es.memory_bytes(),
        }),
    )?;
    Ok(passed)
}

fn workspace_check() -> Result<()> {
    let config = Config {
        variant: Variant::Basic,
        seed: 226,
        population: 128,
        sigma: 0.125,
        learning_rate: 0.25,
        workers: 1,
        memory_budget_bytes: 2 * 1024 * 1024,
    };
    let input = || vec![0.0f32; PARAMETER_COUNT].into_boxed_slice();
    let mut es = Engine::new(config.clone(), input())?;
    let memory = es.memory_bytes();
    let too_small = Config {
        memory_budget_bytes: memory - 1,
        ..config.clone()
    };
    let rejection = Engine::new(too_small, input())
        .err()
        .ok_or("Workspace budget check accepted an undersized limit.")?;
    let report = es.step(|w| f64::from(w[0]))?;
    let mut digest = Sha256::new();
    for &value in es.center() {
        digest.update(value.to_le_bytes());
    }
    emit(
        &json!({"type":"workspace","dimension":PARAMETER_COUNT,"config":config,"memory_bytes":memory,
        "report":report,"center_sha256":format!("{:x}",digest.finalize()),
        "budget_underflow_rejection":rejection}),
    )?;

    for scope in [Scope::FullModel, Scope::FrozenCore, Scope::OutputOnly] {
        let mask = Mask::new(scope);
        let config = Config {
            variant: Variant::babel_mask(scope),
            population: 16,
            ..config.clone()
        };
        let mut es = Engine::new(
            config.clone(),
            vec![-0.0; PARAMETER_COUNT].into_boxed_slice(),
        )?;
        let ranges = mask.mutable_ranges();
        let report = es.step(|w| f64::from(w[ranges[0].start]))?;
        let mut frozen_changed = 0;
        for (i, &after) in es.center().iter().enumerate() {
            if !ranges.iter().any(|r| r.contains(&i)) && after.to_bits() != (-0.0f32).to_bits() {
                frozen_changed += 1;
            }
        }
        assert_eq!(frozen_changed, 0);
        emit(
            &json!({"type":"babel_mask","scope":scope,"config":config,"report":report,
                "editable_coordinates":ranges.iter().map(|r| r.len()).sum::<usize>(),
                "frozen_changed":frozen_changed, "memory_bytes":es.memory_bytes(),
            }),
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let plan: Plan = serde_json::from_str(PLAN)?;
    emit(
        &json!({"type":"header","plan":plan.version,"plan_sha256":format!("{:x}",Sha256::digest(PLAN.as_bytes())),
        "noise_version":NOISE_VERSION,"parameter_dtype":"f32","reduction_dtype":"f64"}),
    )?;
    let mut all_passed = true;
    for name in &plan.variants {
        fixture(&plan, name, false)?;
        fixture(&plan, name, true)?;
        for &seed in &plan.seeds {
            for linear in [false, true] {
                all_passed &= control(&plan, name, seed, linear)?;
            }
        }
    }
    workspace_check()?;
    if !all_passed {
        return Err("A simple ES control missed its preregistered threshold.".into());
    }
    Ok(())
}
