//! Model backend trait, PoE2 exact calculators, and Hybrid-RAG / tool-calling agent runtime.

pub mod agent;
pub mod calc;
pub mod grpo;
pub mod sft_gen;

use anyhow::Result;
use poe2_engine::model::GgufModel;
use poe2_engine::sampler::SamplerConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.2,
            top_p: 0.9,
        }
    }
}

/// Unified interface implemented by both our from-scratch model (Milestone 4)
/// and our native Rust + CUDA GGUF engine (`GgufModel`).
pub trait ModelBackend {
    fn name(&self) -> &str;
    fn generate(&mut self, prompt: &str, params: &GenerationParams) -> Result<String>;
}

pub struct NativeGgufBackend {
    pub label: String,
    pub model: GgufModel,
}

impl ModelBackend for NativeGgufBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn generate(&mut self, prompt: &str, params: &GenerationParams) -> Result<String> {
        let cfg = SamplerConfig {
            temperature: params.temperature,
            top_p: params.top_p,
            ..Default::default()
        };
        let stats = self
            .model
            .generate_streaming(prompt, params.max_tokens, cfg, |_| {})?;
        Ok(stats.text)
    }
}
