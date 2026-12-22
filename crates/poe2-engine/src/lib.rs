//! Unified Rust + CUDA Transformer & Hybrid Gated-DeltaNet engine for `poe2llm`.
//!
//! Supports:
//! - Standard Llama / Qwen2 / Qwen3 Transformers (including `Qwen3-Embedding-0.6B`)
//! - Hybrid **Qwen3.5** (3:1 Gated DeltaNet linear-attention SSM + Gated Full Attention)
//! - Native quantized GGUF formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`)

pub mod bpe_train;
pub mod dataset;
pub mod gguf;
pub mod gguf_write;
pub mod model;
pub mod sampler;
pub mod sft;
pub mod tokenizer;
pub mod train;

use serde::{Deserialize, Serialize};

/// Configuration for Qwen3.5 Gated DeltaNet recurrent layers (None for pure Transformers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaNetConfig {
    pub full_attention_interval: usize,
    pub conv_kernel: usize,
    pub inner_size: usize,
    pub state_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
}

/// Shared architecture configuration used by from-scratch training and pre-trained GGUF models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub deltanet: Option<DeltaNetConfig>,
    /// Learnable per-head RMSNorm on Q and K before RoPE (stabilizes high-LR Muon & FP8 training).
    #[serde(default)]
    pub use_qk_norm: bool,
    /// Value Residuals (`v_l = (1 - sigmoid(alpha_l)) * v_l + sigmoid(alpha_l) * v_0`, ResFormer).
    #[serde(default)]
    pub use_value_residual: bool,
}

impl TransformerConfig {
    /// ~14.7M-parameter (tied embeddings) smoke-test config for rapid local validation.
    pub fn tiny_15m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: 256,
            intermediate_size: 768,
            num_hidden_layers: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            rope_dim: 64,
            max_position_embeddings: 1_024,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        }
    }

    /// ~126M-parameter (tied embeddings, 16 layers) configuration for RTX 5090 BF16 pretraining.
    pub fn starter_125m() -> Self {
        Self::small_125m(32_768)
    }

    pub fn small_125m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: 768,
            intermediate_size: 2_048,
            num_hidden_layers: 16,
            num_attention_heads: 12,
            num_key_value_heads: 4,
            head_dim: 64,
            rope_dim: 64,
            max_position_embeddings: 2_048,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        }
    }

    /// ~304M-parameter (tied embeddings, 24 layers) configuration for RTX 5090 FP8 + Muon training.
    pub fn medium_350m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: 1_024,
            intermediate_size: 2_816,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 64,
            rope_dim: 64,
            max_position_embeddings: 2_048,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        }
    }

    pub fn from_preset(name: &str, vocab_size: usize) -> anyhow::Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "tiny" | "tiny-15m" | "15m" => Ok(Self::tiny_15m(vocab_size)),
            "small" | "small-125m" | "125m" => Ok(Self::small_125m(vocab_size)),
            "medium" | "medium-350m" | "350m" => Ok(Self::medium_350m(vocab_size)),
            other => anyhow::bail!(
                "Unknown model preset `{other}` (supported: tiny-15m, small-125m, medium-350m)"
            ),
        }
    }

    pub fn param_count(&self, tied_embeddings: bool) -> usize {
        let d = self.hidden_size;
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let inter = self.intermediate_size;
        let qk_norm_per_layer = if self.use_qk_norm { 2 * self.head_dim } else { 0 };
        let per_layer = d // attn_norm
            + d * q_dim
            + d * kv_dim
            + d * kv_dim
            + q_dim * d
            + qk_norm_per_layer
            + d // ffn_norm
            + d * inter
            + d * inter
            + inter * d;
        let v_res_params = if self.use_value_residual {
            self.num_hidden_layers.saturating_sub(1)
        } else {
            0
        };
        let emb = self.vocab_size * d;
        let lm_head = if tied_embeddings { 0 } else { self.vocab_size * d };
        emb + self.num_hidden_layers * per_layer + v_res_params + d + lm_head
    }

    pub fn is_recurrent_layer(&self, layer_idx: usize) -> bool {
        match &self.deltanet {
            Some(dn) if dn.full_attention_interval > 0 => {
                !(layer_idx + 1).is_multiple_of(dn.full_attention_interval)
            }
            _ => false,
        }
    }
}
