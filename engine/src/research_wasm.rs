use crate::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use crate::benchmark::{Family, Split, evaluate, tasks};
use crate::evolution::{Archive, Config, ModelLineage, Session};
use crate::guided::parameter_mask::{Mask, Scope};
use crate::parse_address;
use crate::research_cohort::Cohort;
use crate::research_weights::{Distribution, MutationConfig, generate, mutate, statistics};
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;

fn parse<T: DeserializeOwned>(json: &str) -> Result<T, JsError> {
    Ok(serde_json::from_str(json)?)
}
fn json<T: Serialize>(v: &T) -> Result<String, JsError> {
    Ok(serde_json::to_string(v)?)
}
fn error(msg: String) -> JsError {
    JsError::new(&msg)
}

#[wasm_bindgen(js_name=researchFrozenMask)]
pub fn frozen_mask(scope: &str) -> Result<String, JsError> {
    json(&Mask::new(parse::<Scope>(scope)?).description())
}

#[wasm_bindgen(js_name=researchGenerate)]
pub fn generate_model(distribution: &str, seed: &str) -> Result<Vec<u8>, JsError> {
    Ok(
        generate(parse::<Distribution>(distribution)?, parse_address(seed)?)
            .as_bytes()
            .to_vec(),
    )
}

#[wasm_bindgen(js_name=researchWeights)]
pub fn inspect_model(bytes: &[u8]) -> Result<String, JsError> {
    json(&statistics(&BabelAddress::from_bytes(bytes)?))
}

#[wasm_bindgen(js_name=researchMutate)]
pub fn mutate_model(bytes: &[u8], config: &str, seed: &str) -> Result<String, JsError> {
    let (child, changes) = mutate(
        &BabelAddress::from_bytes(bytes)?,
        &parse::<MutationConfig>(config)?,
        parse_address(seed)?,
    )
    .map_err(error)?;
    json(&serde_json::json!({"hex":child.to_hex(),"changes":changes}))
}

#[wasm_bindgen(js_name=researchManualMutation)]
pub fn manual_mutation(
    bytes: &[u8],
    config: &str,
    seed: &str,
    previous: &str,
) -> Result<String, JsError> {
    let parent = BabelAddress::from_bytes(bytes)?;
    let mut trail = if previous.is_empty() {
        ModelLineage::new(&parent)
    } else {
        ModelLineage::from_json(previous).map_err(error)?
    };
    let child = trail
        .append(&parent, parse(config)?, parse_address(seed)?)
        .map_err(error)?;
    json(&serde_json::json!({"hex":child.to_hex(),"lineage":trail}))
}

#[wasm_bindgen(js_name=researchRestoreLineage)]
pub fn restore_lineage(text: &str) -> Result<Vec<u8>, JsError> {
    Ok(ModelLineage::from_json(text)
        .map_err(error)?
        .restore()
        .map_err(error)?
        .as_bytes()
        .to_vec())
}

#[wasm_bindgen(js_name=researchBenchmark)]
pub fn benchmark_model(
    bytes: &[u8],
    family: &str,
    split: &str,
    seed: u32,
    rounds: u32,
) -> Result<String, JsError> {
    let suite = tasks(
        parse::<Family>(family)?,
        parse::<Split>(split)?,
        seed,
        rounds,
    )
    .map_err(error)?;
    json(&evaluate(
        &BabelMind::new(BabelAddress::from_bytes(bytes)?),
        &suite,
    ))
}

#[wasm_bindgen]
pub struct WasmResearchRun(Session);
#[wasm_bindgen]
impl WasmResearchRun {
    #[wasm_bindgen(constructor)]
    pub fn new(config: &str, starts: &[u8]) -> Result<Self, JsError> {
        if !starts.len().is_multiple_of(ADDRESS_BYTES) || starts.len() > 64 * ADDRESS_BYTES {
            return Err(JsError::new("Invalid starting population."));
        }
        let starts = starts
            .chunks_exact(ADDRESS_BYTES)
            .map(BabelAddress::from_bytes)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self(
            Session::new(parse::<Config>(config)?, starts).map_err(error)?,
        ))
    }
    #[wasm_bindgen(js_name=attachLineages)]
    pub fn attach_lineages(&mut self, lineages: &str) -> Result<(), JsError> {
        self.0.attach_lineages(parse(lineages)?).map_err(error)
    }
    pub fn step(&mut self, active_ms: u32) -> Result<String, JsError> {
        self.0.step(active_ms).map_err(error)?;
        json(&self.0.progress())
    }
    pub fn stop(&mut self) {
        self.0.stop("user");
    }
    pub fn checkpoint(&self, active_ms: u32) -> Result<String, JsError> {
        self.0.checkpoint(active_ms).map_err(error)
    }
    #[wasm_bindgen(js_name=resumeCheckpoint)]
    pub fn resume_checkpoint(text: &str) -> Result<WasmResearchRun, JsError> {
        Ok(Self(Session::resume_checkpoint(text).map_err(error)?))
    }
    #[wasm_bindgen(js_name=activeMilliseconds)]
    pub fn active_milliseconds(&self) -> u32 {
        self.0.progress().work.elapsed_ms
    }

    pub fn finish(mut self, runtime: String, active_ms: u32) -> Result<WasmExperiment, JsError> {
        self.0.update_elapsed(active_ms);
        Ok(WasmExperiment(Cohort::new(
            self.0.finish(runtime).map_err(error)?,
        )))
    }
}

#[wasm_bindgen]
pub struct WasmExperiment(Cohort<Archive>);
#[wasm_bindgen]
impl WasmExperiment {
    #[wasm_bindgen(js_name=fromJSON)]
    pub fn from_json(text: &str) -> Result<Self, JsError> {
        Ok(Self(Cohort::new(Archive::from_json(text).map_err(error)?)))
    }
    pub fn json(&self) -> Result<String, JsError> {
        json(&self.0.archive)
    }
    pub fn assess(&mut self, rounds: u32, finalists: u32) -> Result<String, JsError> {
        json(self.0.archive.assess(rounds, finalists).map_err(error)?)
    }
    #[wasm_bindgen(js_name=assessDesign)]
    pub fn assess_design(
        &mut self,
        rounds: u32,
        finalists: u32,
        exploratory: bool,
        seed: u32,
    ) -> Result<String, JsError> {
        json(
            self.0
                .archive
                .assess_with_design(rounds, finalists, seed, exploratory)
                .map_err(error)?,
        )
    }
    #[wasm_bindgen(js_name=assessGuided)]
    pub fn assess_guided(
        &mut self,
        seed: u32,
        rounds: u32,
        comparisons: u32,
        exploratory: bool,
    ) -> Result<String, JsError> {
        json(
            self.0
                .archive
                .assess_guided(seed, rounds, comparisons, exploratory)
                .map_err(error)?,
        )
    }
    #[wasm_bindgen(js_name=assessFrozenCore)]
    pub fn assess_frozen_core(
        &mut self,
        seed: u32,
        rounds: u32,
        comparisons: u32,
        exploratory: bool,
    ) -> Result<String, JsError> {
        json(
            self.0
                .archive
                .assess_frozen_core(seed, rounds, comparisons, exploratory)
                .map_err(error)?,
        )
    }
    pub fn lineage(&self, index: usize) -> Result<String, JsError> {
        json(&self.0.archive.lineage(index).map_err(error)?)
    }
    pub fn restore(&self, index: usize) -> Result<Vec<u8>, JsError> {
        Ok(self
            .0
            .archive
            .restore(index)
            .map_err(error)?
            .as_bytes()
            .to_vec())
    }

    #[wasm_bindgen(js_name=cohortStep)]
    pub fn cohort_step(&mut self, max_models: u32) -> Result<bool, JsError> {
        self.0.step(max_models as usize).map_err(error)
    }

    pub fn cohort(&mut self) -> Result<String, JsError> {
        self.0.step(usize::MAX).map_err(error)?;
        json(&self.0.summary())
    }
}

#[wasm_bindgen(js_name=researchReference)]
pub fn research_reference(
    checkpoint: &[u8],
    prompt: &str,
    max_bytes: u32,
    suite: &str,
) -> Result<String, JsError> {
    use crate::benchmark::v2;
    use crate::guided::reference::Reference;
    if prompt.is_empty() || prompt.len() > crate::CONTEXT_LENGTH || !(1..=16).contains(&max_bytes) {
        return Err(JsError::new(
            "Use a 1–128 byte prompt and 1–16 generated bytes.",
        ));
    }
    let reference = Reference::from_safetensors(checkpoint).map_err(error)?;
    let address = reference.q8();
    let hex = address.to_hex();
    let q8 = BabelMind::new(address);
    let assessment = if suite.is_empty() {
        None
    } else {
        let suite: v2::Suite = parse(suite)?;
        if suite.partition != v2::Partition::Validation {
            return Err(JsError::new("Reference Lab exposes validation tasks."));
        }
        Some([
            reference.assess(suite, 12).map_err(error)?,
            v2::assess(&q8, suite, 12).map_err(error)?,
        ])
    };
    let fp32_logits = reference.forward(prompt.as_bytes())?;
    let q8_logits = q8.forward(prompt.as_bytes())?;
    json(&serde_json::json!({
        "provenance": reference.provenance, "hex": hex, "model_id": q8.model_id(),
        "fp32": reference.generate(prompt, max_bytes as usize),
        "q8": q8.generate_text(prompt, max_bytes as usize, false),
        "fp32_logits": fp32_logits.last().map(|row| row.as_slice()),
        "q8_logits": q8_logits.last().map(|row| row.as_slice()),
        "assessment": assessment,
    }))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct InterventionRequest {
    scope: String,
    operation: crate::guided::sensitivity::Intervention,
    family: Family,
    seed: u32,
}

#[wasm_bindgen(js_name=researchIntervention)]
pub fn research_intervention(bytes: &[u8], donor: &[u8], config: &str) -> Result<String, JsError> {
    use crate::benchmark::v2;
    use crate::guided::sensitivity;
    let request: InterventionRequest = parse(config)?;
    let parent = BabelAddress::from_bytes(bytes)?;
    let donor = if donor.is_empty() {
        None
    } else {
        Some(BabelAddress::from_bytes(donor)?)
    };
    let (child, changed) = sensitivity::apply(
        &parent,
        &request.scope,
        request.operation,
        u64::from(request.seed),
        donor.as_ref(),
    )
    .map_err(error)?;
    let suite = v2::Suite {
        family: request.family,
        partition: v2::Partition::Discovery,
        seed: 6301,
        rounds: 8,
    }
    .tasks()
    .map_err(error)?;
    let hex = child.to_hex();
    let before = v2::evaluate_discovery(&BabelMind::new(parent), &suite);
    let after = v2::evaluate_discovery(&BabelMind::new(child), &suite);
    json(&serde_json::json!({ "hex": hex, "changed": changed, "before": before, "after": after }))
}

#[wasm_bindgen(js_name=researchTensorScope)]
pub fn research_tensor_scope(scope: &str) -> Result<String, JsError> {
    json(&crate::guided::sensitivity::tensor_names(scope).map_err(error)?)
}

#[wasm_bindgen]
pub struct WasmBehaviorRun(crate::behavior::Run);

#[wasm_bindgen]
impl WasmBehaviorRun {
    #[wasm_bindgen(constructor)]
    pub fn new(suite: &str, config: &str, budget: u32, limits: &str) -> Result<Self, JsError> {
        crate::behavior::Run::search(parse(suite)?, parse(config)?, budget, parse(limits)?)
            .map(Self)
            .map_err(error)
    }

    pub fn mapping(
        suite: &str,
        group: &str,
        title: &str,
        budget: u32,
        limits: &str,
    ) -> Result<Self, JsError> {
        crate::behavior::Run::mapping(
            parse(suite)?,
            parse(group)?,
            title.into(),
            budget,
            parse(limits)?,
        )
        .map(Self)
        .map_err(error)
    }

    pub fn restore(archive: &str) -> Result<Self, JsError> {
        crate::behavior::Run::import(archive)
            .map(Self)
            .map_err(error)
    }

    pub fn add_model(&mut self, bytes: &[u8], name: &str) -> Result<(), JsError> {
        let address = BabelAddress::from_bytes(bytes)?;
        let source = crate::behavior::Origin::Imported {
            source: "Local Q8 file".into(),
            name: name.into(),
        };
        self.0.add(address, source).map_err(error)
    }

    pub fn step(&mut self) -> Result<bool, JsError> {
        self.0.step().map_err(error)
    }

    pub fn view(&self) -> Result<String, JsError> {
        self.0.view().map_err(error)
    }

    pub fn checkpoint(&self) -> Result<String, JsError> {
        self.0.export().map_err(error)
    }

    pub fn address(&self, id: &str) -> Result<Vec<u8>, JsError> {
        self.0
            .atlas()
            .model(id)
            .map(|model| model.address.as_bytes().to_vec())
            .ok_or_else(|| error("Model address is absent from the archive.".into()))
    }

    pub fn inspect(&self, id: &str) -> Result<String, JsError> {
        let model = self
            .0
            .atlas()
            .model(id)
            .ok_or_else(|| error("Model is absent from the archive.".into()))?;
        json(&serde_json::json!({
            "id": id,
            "profile": model.profile,
            "origin": model.origin,
            "ordinal": model.ordinal,
            "independent": model.independent,
            "validated": model.independent.as_ref().is_some_and(crate::behavior::Independent::validated),
            "tasks": self.0.bank().tasks.iter().map(|task| [&task.prompt, &task.target]).collect::<Vec<_>>(),
        }))
    }
}
