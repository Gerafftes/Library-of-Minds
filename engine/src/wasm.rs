use wasm_bindgen::prelude::*;

use crate::inference::Generation;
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

impl WasmMind {
    fn with_model(mind: Mind) -> Self {
        Self {
            mind,
            generation: Generation::new(),
        }
    }
}
