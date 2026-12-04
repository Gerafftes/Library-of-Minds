use crate::babel::{ADDRESS_BYTES, BabelAddress, BabelMind};
use crate::benchmark::{Family, Split, evaluate, tasks};
use crate::evolution::{Archive, Config, ModelLineage, Session};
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
