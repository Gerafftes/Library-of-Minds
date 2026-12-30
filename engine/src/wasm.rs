use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::babel::{BabelAddress, BabelMind};
use crate::inference::Generation;
use crate::search::{
    BabelSearchConfig, BabelSearchStrategy, SearchConfig, SearchMode, SearchResult, SearchSession,
    SearchStrategy,
};
use crate::{
    CONTEXT_LENGTH, Mind, VOCAB_SIZE, Weights, create_model, export_model, import_model,
    parse_address,
};

fn step_with_logits(
    generation: &mut Generation,
    weights: &Weights,
    logits: &mut [f32],
) -> Result<i32, JsError> {
    if logits.len() != VOCAB_SIZE {
        return Err(JsError::new(
            "Expected one score for each of the 256 bytes.",
        ));
    }
    let Some((byte, scores)) = generation.step_with_logits(weights) else {
        return Ok(-1);
    };
    logits.copy_from_slice(&scores);
    Ok(i32::from(byte))
}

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
        self.generation
            .step(&self.mind.weights)
            .map_or(-1, i32::from)
    }

    #[wasm_bindgen(js_name = stepWithLogits)]
    pub fn step_with_logits(&mut self, logits: &mut [f32]) -> Result<i32, JsError> {
        step_with_logits(&mut self.generation, &self.mind.weights, logits)
    }

    #[wasm_bindgen(js_name = exportModel)]
    pub fn export_model(&self) -> Result<Vec<u8>, JsError> {
        Ok(export_model(&self.mind)?)
    }
}

#[wasm_bindgen]
pub struct WasmBabelMind {
    mind: BabelMind,
    generation: Generation,
}

#[wasm_bindgen]
impl WasmBabelMind {
    #[wasm_bindgen(js_name = fromAddress)]
    pub fn from_address(bytes: &[u8]) -> Result<WasmBabelMind, JsError> {
        Ok(Self::with_model(BabelMind::new(BabelAddress::from_bytes(
            bytes,
        )?)))
    }

    #[wasm_bindgen(js_name = fromFile)]
    pub fn from_file(bytes: &[u8]) -> Result<WasmBabelMind, JsError> {
        Ok(Self::with_model(BabelMind::new(BabelAddress::from_file(
            bytes,
        )?)))
    }

    #[wasm_bindgen(js_name = fromHex)]
    pub fn from_hex(hex: &str) -> Result<WasmBabelMind, JsError> {
        Ok(Self::with_model(BabelMind::new(BabelAddress::from_hex(
            hex,
        )?)))
    }

    pub fn random() -> Result<WasmBabelMind, JsError> {
        let address = BabelAddress::random().map_err(|error| JsError::new(&error.to_string()))?;
        Ok(Self::with_model(BabelMind::new(address)))
    }

    pub fn seeded(seed: &str) -> Result<WasmBabelMind, JsError> {
        Ok(Self::with_model(BabelMind::new(BabelAddress::seeded(
            parse_address(seed)?,
            0,
        ))))
    }

    #[wasm_bindgen(js_name = convertV1)]
    pub fn convert_v1(address: &str) -> Result<WasmBabelMind, JsError> {
        let v1 = create_model(parse_address(address)?);
        Ok(Self::with_model(BabelMind::convert_v1(&v1)))
    }

    pub fn metadata(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&self.mind.metadata())?)
    }

    pub fn histogram(&self) -> Vec<u32> {
        self.mind.address().histogram().to_vec()
    }

    pub fn address(&self) -> Vec<u8> {
        self.mind.address().as_bytes().to_vec()
    }

    #[wasm_bindgen(js_name = exportFile)]
    pub fn export_file(&self) -> Vec<u8> {
        self.mind.address().to_file()
    }

    #[wasm_bindgen(js_name = exportHex)]
    pub fn export_hex(&self) -> String {
        self.mind.address().to_hex()
    }

    pub fn next(&mut self) {
        self.generation.stop();
        self.mind.next();
    }

    pub fn previous(&mut self) {
        self.generation.stop();
        self.mind.previous();
    }

    pub fn weights(&self, name: &str, q8: bool) -> Result<Vec<f32>, JsError> {
        let values = if q8 {
            self.mind
                .get_q8_matrix(name)
                .map(|codes| codes.into_iter().map(f32::from).collect())
        } else {
            self.mind
                .get_weight_matrix(name)
                .map(|matrix| matrix.values.to_vec())
        };
        values.ok_or_else(|| JsError::new("Unknown weight matrix."))
    }

    pub fn forward(&self, tokens: &[u8]) -> Result<Vec<f32>, JsError> {
        Ok(self.mind.forward(tokens)?.into_iter().flatten().collect())
    }

    pub fn start(&mut self, prompt: &str, max_bytes: u32, valid_utf8: bool) {
        self.generation
            .start(prompt, max_bytes as usize, valid_utf8);
    }

    pub fn step(&mut self) -> i32 {
        self.generation
            .step(&self.mind.weights)
            .map_or(-1, i32::from)
    }

    #[wasm_bindgen(js_name = stepWithLogits)]
    pub fn step_with_logits(&mut self, logits: &mut [f32]) -> Result<i32, JsError> {
        step_with_logits(&mut self.generation, &self.mind.weights, logits)
    }

    #[wasm_bindgen(js_name = compareV1)]
    pub fn compare_v1(&self, prompt: &str, max_bytes: u32) -> Result<String, JsError> {
        if max_bytes as usize > CONTEXT_LENGTH {
            return Err(JsError::new(
                "Comparison supports up to 128 generated bytes.",
            ));
        }
        let comparison = self
            .mind
            .compare_v1(prompt, max_bytes as usize)
            .ok_or_else(|| {
                JsError::new("Convert a v1 address to compare it with its Babel mind.")
            })?;
        Ok(serde_json::to_string(&comparison)?)
    }
}

impl WasmBabelMind {
    fn with_model(mind: BabelMind) -> Self {
        Self {
            mind,
            generation: Generation::new(),
        }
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

#[derive(Serialize)]
struct BabelSearchResult<'a> {
    #[serde(flatten)]
    result: &'a SearchResult,
    model_id: &'a str,
}

#[wasm_bindgen]
pub struct WasmBabelSearch {
    session: SearchSession,
}

#[wasm_bindgen]
impl WasmBabelSearch {
    #[wasm_bindgen(constructor)]
    pub fn new(config_json: &str, sequential_raw: &[u8]) -> Result<WasmBabelSearch, JsError> {
        let options: SearchOptions = serde_json::from_str(config_json)?;
        let strategy = match options.strategy {
            Strategy::Random if sequential_raw.is_empty() => BabelSearchStrategy::Random {
                seed: parse_address(&options.address)?,
            },
            Strategy::Random => {
                return Err(JsError::new(
                    "Random search uses a seed and an empty sequential address.",
                ));
            }
            Strategy::Sequential => BabelSearchStrategy::Sequential {
                start: BabelAddress::from_bytes(sequential_raw)?,
            },
        };
        let session = SearchSession::new_babel(BabelSearchConfig {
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
        let results: Vec<_> = self
            .session
            .results()
            .iter()
            .map(|result| BabelSearchResult {
                result,
                model_id: &result.address,
            })
            .collect();
        Ok(serde_json::to_string(&results)?)
    }

    #[wasm_bindgen(js_name = resultAddress)]
    pub fn result_address(&self, position: u32) -> Result<Vec<u8>, JsError> {
        let address = self
            .session
            .result_address(position)
            .ok_or_else(|| JsError::new("That result is no longer retained."))?;
        Ok(address.as_bytes().to_vec())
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
