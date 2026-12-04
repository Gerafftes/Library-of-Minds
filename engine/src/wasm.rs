use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::inference::Generation;
use crate::search::{SearchConfig, SearchMode, SearchSession, SearchStrategy};
use crate::{Mind, create_model, export_model, import_model, parse_address};

#[wasm_bindgen]
pub struct WasmMind {
    mind: Mind,
    generation: Generation,
}

#[wasm_bindgen]
impl WasmMind {
    #[wasm_bindgen(constructor)]
    pub fn new(address: &str) -> Result<WasmMind, JsError> {
        Ok(Self::with_model(create_model(parse_address(address)?)))
    }

    #[wasm_bindgen(js_name = importModel)]
    pub fn import_model(bytes: &[u8]) -> Result<WasmMind, JsError> {
        Ok(Self::with_model(import_model(bytes)?))
    }

    pub fn statistics(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&self.mind.get_model_statistics())?)
    }

    pub fn weights(&self, name: &str) -> Result<Vec<f32>, JsError> {
        self.mind
            .get_weight_matrix(name)
            .map(|matrix| matrix.values.to_vec())
            .ok_or_else(|| JsError::new("Unknown weight matrix."))
    }

    pub fn forward(&self, tokens: &[u8]) -> Result<Vec<f32>, JsError> {
        Ok(self.mind.forward(tokens)?.into_iter().flatten().collect())
    }

    pub fn start(&mut self, prompt: &str, max_bytes: u32, valid_utf8: bool) {
        self.generation
            .start(prompt, max_bytes as usize, valid_utf8);
    }

    pub fn step(&mut self) -> i32 {
        self.generation.step(&self.mind).map_or(-1, i32::from)
    }

    #[wasm_bindgen(js_name = exportModel)]
    pub fn export_model(&self) -> Result<Vec<u8>, JsError> {
        Ok(export_model(&self.mind)?)
    }
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn monotonic_milliseconds() -> f64;
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Strategy {
    Random,
    Sequential,
}

#[derive(Deserialize)]
struct SearchOptions {
    prompt: String,
    target: String,
    strategy: Strategy,
    address: String,
    mode: SearchMode,
    budget: u32,
    max_results: u32,
}

#[wasm_bindgen]
pub struct WasmSearch {
    session: SearchSession,
}

#[wasm_bindgen]
impl WasmSearch {
    #[wasm_bindgen(constructor)]
    pub fn new(config_json: &str) -> Result<WasmSearch, JsError> {
        let options: SearchOptions = serde_json::from_str(config_json)?;
        let address = parse_address(&options.address)?;
        let strategy = match options.strategy {
            Strategy::Random => SearchStrategy::Random { seed: address },
            Strategy::Sequential => SearchStrategy::Sequential { start: address },
        };
        let session = SearchSession::new(SearchConfig {
            prompt: options.prompt,
            target: options.target,
            strategy,
            mode: options.mode,
            budget: options.budget,
            max_results: options.max_results,
        })?;
        Ok(Self { session })
    }

    pub fn step(&mut self, work_units: u32) {
        self.session.step(work_units, monotonic_milliseconds);
    }

    pub fn progress(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&self.session.progress())?)
    }

    pub fn results(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(self.session.results())?)
    }

    pub fn pause(&mut self) {
        self.session.pause();
    }

    pub fn resume(&mut self) {
        self.session.resume();
    }

    pub fn cancel(&mut self) {
        self.session.cancel();
    }
}

impl WasmMind {
    fn with_model(mind: Mind) -> Self {
        Self {
            mind,
            generation: Generation::new(),
        }
    }
}
