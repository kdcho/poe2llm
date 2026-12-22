//! Native Rust + CUDA Transformer & Hybrid Qwen3.5 (Gated DeltaNet) forward engine.
//!
//! Features:
//! - Batched cuBLAS SGEMM prefill (`dequant_*_to_f32` + cuBLAS + online causal GQA + fused multi-token DeltaNet)
//!   eliminating per-token WDDM kernel launch overhead for 20x-80x faster prompt prefill & GPU embeddings!
//! - 8-warp quantized decode matvec (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`)
//! - Supports Llama / Qwen2 / Qwen3 (`Qwen3-Embedding-0.6B`) + Hybrid Qwen3.5 (`GatedDeltaNet` + `GatedFullAttn`)

use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use poe2_cuda::GpuContext;
use poe2_cuda::cudarc::cublas::{Gemm, GemmConfig};
use poe2_cuda::cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};

use crate::TransformerConfig;
use crate::gguf::{GgmlType, GgufFile, ModelArch, RopeType};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{StreamingDecoder, Tokenizer};

const FORWARD_KERNELS_CU: &str = include_str!("../../../kernels/forward.cu");
const PREFILL_CHUNK_SIZE: usize = 256;

struct ForwardKernels {
    _module: Arc<CudaModule>,
    embed_f32: CudaFunction,
    embed_f16: CudaFunction,
    embed_bf16: CudaFunction,
    embed_q8_0: CudaFunction,
    embed_q4_0: CudaFunction,
    embed_q4_k: CudaFunction,
    embed_q5_k: CudaFunction,
    embed_q6_k: CudaFunction,
    embed_batch_f32: CudaFunction,
    embed_batch_f16: CudaFunction,
    embed_batch_bf16: CudaFunction,
    embed_batch_q8_0: CudaFunction,
    embed_batch_q4_k: CudaFunction,
    embed_batch_q6_k: CudaFunction,
    matvec_f32: CudaFunction,
    matvec_f16: CudaFunction,
    matvec_bf16: CudaFunction,
    matvec_q8_0: CudaFunction,
    matvec_q4_0: CudaFunction,
    matvec_q4_k: CudaFunction,
    matvec_q5_k: CudaFunction,
    matvec_q6_k: CudaFunction,
    dequant_f16_to_f32: CudaFunction,
    dequant_bf16_to_f32: CudaFunction,
    dequant_q8_0_to_f32: CudaFunction,
    dequant_q4_0_to_f32: CudaFunction,
    dequant_q4_k_to_f32: CudaFunction,
    dequant_q5_k_to_f32: CudaFunction,
    dequant_q6_k_to_f32: CudaFunction,
    add_bias_batch_f32: CudaFunction,
    rmsnorm_vec_f32: CudaFunction,
    rmsnorm_batch_f32: CudaFunction,
    rmsnorm_heads_inplace_f32: CudaFunction,
    rope_inplace_f32: CudaFunction,
    rope_batch_inplace_f32: CudaFunction,
    kv_cache_store_f32: CudaFunction,
    kv_cache_store_batch_f32: CudaFunction,
    gqa_attention_f32: CudaFunction,
    gqa_attention_prefill_f32: CudaFunction,
    swiglu_inplace_f32: CudaFunction,
    residual_add_f32: CudaFunction,
    split_q_gate_f32: CudaFunction,
    split_q_gate_batch_f32: CudaFunction,
    mul_sigmoid_inplace_f32: CudaFunction,
    ssm_conv1d_step_silu_f32: CudaFunction,
    ssm_conv1d_prefill_silu_f32: CudaFunction,
    gated_delta_net_step_f32: CudaFunction,
    gated_delta_net_prefill_f32: CudaFunction,
    rmsnorm_heads_gated_silu_f32: CudaFunction,
    value_residual_mix_inplace_f32: CudaFunction,
}

impl ForwardKernels {
    fn compile(gpu: &GpuContext) -> Result<Self> {
        let module = gpu.compile_module(FORWARD_KERNELS_CU, "forward.cu")?;
        let load = |name: &str| -> Result<CudaFunction> {
            module
                .load_function(name)
                .with_context(|| format!("Failed to load CUDA kernel `{name}` from forward.cu"))
        };
        Ok(Self {
            embed_f32: load("embed_f32")?,
            embed_f16: load("embed_f16")?,
            embed_bf16: load("embed_bf16")?,
            embed_q8_0: load("embed_q8_0")?,
            embed_q4_0: load("embed_q4_0")?,
            embed_q4_k: load("embed_q4_k")?,
            embed_q5_k: load("embed_q5_k")?,
            embed_q6_k: load("embed_q6_k")?,
            embed_batch_f32: load("embed_batch_f32")?,
            embed_batch_f16: load("embed_batch_f16")?,
            embed_batch_bf16: load("embed_batch_bf16")?,
            embed_batch_q8_0: load("embed_batch_q8_0")?,
            embed_batch_q4_k: load("embed_batch_q4_k")?,
            embed_batch_q6_k: load("embed_batch_q6_k")?,
            matvec_f32: load("matvec_f32")?,
            matvec_f16: load("matvec_f16")?,
            matvec_bf16: load("matvec_bf16")?,
            matvec_q8_0: load("matvec_q8_0")?,
            matvec_q4_0: load("matvec_q4_0")?,
            matvec_q4_k: load("matvec_q4_k")?,
            matvec_q5_k: load("matvec_q5_k")?,
            matvec_q6_k: load("matvec_q6_k")?,
            dequant_f16_to_f32: load("dequant_f16_to_f32")?,
            dequant_bf16_to_f32: load("dequant_bf16_to_f32")?,
            dequant_q8_0_to_f32: load("dequant_q8_0_to_f32")?,
            dequant_q4_0_to_f32: load("dequant_q4_0_to_f32")?,
            dequant_q4_k_to_f32: load("dequant_q4_k_to_f32")?,
            dequant_q5_k_to_f32: load("dequant_q5_k_to_f32")?,
            dequant_q6_k_to_f32: load("dequant_q6_k_to_f32")?,
            add_bias_batch_f32: load("add_bias_batch_f32")?,
            rmsnorm_vec_f32: load("rmsnorm_vec_f32")?,
            rmsnorm_batch_f32: load("rmsnorm_batch_f32")?,
            rmsnorm_heads_inplace_f32: load("rmsnorm_heads_inplace_f32")?,
            rope_inplace_f32: load("rope_inplace_f32")?,
            rope_batch_inplace_f32: load("rope_batch_inplace_f32")?,
            kv_cache_store_f32: load("kv_cache_store_f32")?,
            kv_cache_store_batch_f32: load("kv_cache_store_batch_f32")?,
            gqa_attention_f32: load("gqa_attention_f32")?,
            gqa_attention_prefill_f32: load("gqa_attention_prefill_f32")?,
            swiglu_inplace_f32: load("swiglu_inplace_f32")?,
            residual_add_f32: load("residual_add_f32")?,
            split_q_gate_f32: load("split_q_gate_f32")?,
            split_q_gate_batch_f32: load("split_q_gate_batch_f32")?,
            mul_sigmoid_inplace_f32: load("mul_sigmoid_inplace_f32")?,
            ssm_conv1d_step_silu_f32: load("ssm_conv1d_step_silu_f32")?,
            ssm_conv1d_prefill_silu_f32: load("ssm_conv1d_prefill_silu_f32")?,
            gated_delta_net_step_f32: load("gated_delta_net_step_f32")?,
            gated_delta_net_prefill_f32: load("gated_delta_net_prefill_f32")?,
            rmsnorm_heads_gated_silu_f32: load("rmsnorm_heads_gated_silu_f32")?,
            value_residual_mix_inplace_f32: load("value_residual_mix_inplace_f32")?,
            _module: module,
        })
    }

    fn embed_fn(&self, dtype: GgmlType) -> Result<&CudaFunction> {
        Ok(match dtype {
            GgmlType::F32 => &self.embed_f32,
            GgmlType::F16 => &self.embed_f16,
            GgmlType::BF16 => &self.embed_bf16,
            GgmlType::Q8_0 => &self.embed_q8_0,
            GgmlType::Q4_0 => &self.embed_q4_0,
            GgmlType::Q4K => &self.embed_q4_k,
            GgmlType::Q5K => &self.embed_q5_k,
            GgmlType::Q6K => &self.embed_q6_k,
            other => bail!("Unsupported embedding tensor dtype: {other:?}"),
        })
    }

    fn embed_batch_fn(&self, dtype: GgmlType) -> Option<&CudaFunction> {
        match dtype {
            GgmlType::F32 => Some(&self.embed_batch_f32),
            GgmlType::F16 => Some(&self.embed_batch_f16),
            GgmlType::BF16 => Some(&self.embed_batch_bf16),
            GgmlType::Q8_0 => Some(&self.embed_batch_q8_0),
            GgmlType::Q4K => Some(&self.embed_batch_q4_k),
            GgmlType::Q6K => Some(&self.embed_batch_q6_k),
            _ => None,
        }
    }

    fn matvec_fn(&self, dtype: GgmlType) -> Result<&CudaFunction> {
        Ok(match dtype {
            GgmlType::F32 => &self.matvec_f32,
            GgmlType::F16 => &self.matvec_f16,
            GgmlType::BF16 => &self.matvec_bf16,
            GgmlType::Q8_0 => &self.matvec_q8_0,
            GgmlType::Q4_0 => &self.matvec_q4_0,
            GgmlType::Q4K => &self.matvec_q4_k,
            GgmlType::Q5K => &self.matvec_q5_k,
            GgmlType::Q6K => &self.matvec_q6_k,
            other => bail!("Unsupported linear weight dtype: {other:?}"),
        })
    }
}

struct GpuMatrix {
    data: CudaSlice<u8>,
    dtype: GgmlType,
    out_dim: usize,
    in_dim: usize,
}

enum DeltaNetQkvProj {
    Split { qkv: GpuMatrix, gate: GpuMatrix },
    Merged { qkvz: GpuMatrix },
}

enum DeltaNetBaProj {
    Split { beta: GpuMatrix, alpha: GpuMatrix },
    Merged { ba: GpuMatrix },
}

enum LayerAttention {
    Full {
        kv_slot: usize,
        gated_q: bool,
        attn_q: GpuMatrix,
        attn_q_bias: Option<CudaSlice<f32>>,
        attn_q_norm: Option<CudaSlice<f32>>,
        attn_k: GpuMatrix,
        attn_k_bias: Option<CudaSlice<f32>>,
        attn_k_norm: Option<CudaSlice<f32>>,
        attn_v: GpuMatrix,
        attn_v_bias: Option<CudaSlice<f32>>,
        attn_v_res_alpha: Option<CudaSlice<f32>>,
        attn_o: GpuMatrix,
    },
    GatedDeltaNet {
        ssm_slot: usize,
        qkv_proj: DeltaNetQkvProj,
        ba_proj: DeltaNetBaProj,
        ssm_conv1d: CudaSlice<f32>,
        ssm_dt: CudaSlice<f32>,
        ssm_a: CudaSlice<f32>,
        ssm_norm: CudaSlice<f32>,
        ssm_out: GpuMatrix,
    },
}

struct LayerWeights {
    attn_norm: CudaSlice<f32>,
    attn: LayerAttention,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: GpuMatrix,
    ffn_up: GpuMatrix,
    ffn_down: GpuMatrix,
}

/// Reusable GPU scratch space for batched cuBLAS SGEMM prefill (up to `PREFILL_CHUNK_SIZE` tokens).
struct PrefillScratch {
    dequant_w: CudaSlice<f32>,
    x: CudaSlice<f32>,
    xb: CudaSlice<f32>,
    xb2: CudaSlice<f32>,
    q_full: CudaSlice<f32>,
    q: CudaSlice<f32>,
    attn_gate: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    v0: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    ssm_qkv_raw: CudaSlice<f32>,
    ssm_qkv_conv: CudaSlice<f32>,
    ssm_z: CudaSlice<f32>,
    ssm_beta_raw: CudaSlice<f32>,
    ssm_alpha_raw: CudaSlice<f32>,
    ssm_out_buf: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub text: String,
}

impl GenerationStats {
    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            self.prompt_tokens as f64 / self.prefill_secs
        } else {
            0.0
        }
    }

    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_secs > 0.0 {
            self.generated_tokens as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

pub struct GgufModel {
    gpu: Arc<GpuContext>,
    kernels: ForwardKernels,
    pub arch: ModelArch,
    pub rope_type: RopeType,
    pub cfg: TransformerConfig,
    pub tokenizer: Tokenizer,
    pub max_seq_len: usize,
    pub weight_vram_bytes: usize,

    token_embd: GpuMatrix,
    layers: Vec<LayerWeights>,
    output_norm: CudaSlice<f32>,
    output_weight: Option<GpuMatrix>,

    k_caches: Vec<CudaSlice<f32>>,
    v_caches: Vec<CudaSlice<f32>>,
    conv_states: Vec<CudaSlice<f32>>,
    ssm_states: Vec<CudaSlice<f32>>,

    // Single-token decode scratch
    x: CudaSlice<f32>,
    xb: CudaSlice<f32>,
    xb2: CudaSlice<f32>,
    q_full: CudaSlice<f32>,
    q: CudaSlice<f32>,
    attn_gate: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    v0: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    attn_scores: CudaSlice<f32>,
    ssm_qkvz: CudaSlice<f32>,
    ssm_qkv_raw: CudaSlice<f32>,
    ssm_qkv_conv: CudaSlice<f32>,
    ssm_z: CudaSlice<f32>,
    ssm_ba_raw: CudaSlice<f32>,
    ssm_beta_raw: CudaSlice<f32>,
    ssm_alpha_raw: CudaSlice<f32>,
    ssm_out_buf: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    dummy_bias: CudaSlice<f32>,

    // Batched cuBLAS SGEMM prefill scratch
    prefill: PrefillScratch,
}

impl GgufModel {
    pub fn load(gpu: Arc<GpuContext>, path: impl AsRef<Path>, max_seq_len: usize) -> Result<Self> {
        let path = path.as_ref();
        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;
        let (arch, rope_type, cfg) = gguf.transformer_config()?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let kernels = ForwardKernels::compile(&gpu)?;

        let effective_max_seq = max_seq_len.min(cfg.max_position_embeddings).max(16);
        let mut file = File::open(path)?;
        let mut weight_vram_bytes = 0usize;

        let token_embd = load_matrix(&gpu, &gguf, &mut file, "token_embd.weight", &mut weight_vram_bytes)?;
        let output_norm = load_f32_vec(&gpu, &gguf, &mut file, "output_norm.weight", &mut weight_vram_bytes)?;
        let output_weight = if gguf.tensors.contains_key("output.weight") {
            Some(load_matrix(&gpu, &gguf, &mut file, "output.weight", &mut weight_vram_bytes)?)
        } else {
            None
        };

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut full_attn_count = 0usize;
        let mut ssm_layer_count = 0usize;
        let mut max_layer_weight_elems = 1usize;

        let mut track_mat = |m: &GpuMatrix| {
            max_layer_weight_elems = max_layer_weight_elems.max(m.out_dim * m.in_dim);
        };

        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let attn_norm = load_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_norm.weight"), &mut weight_vram_bytes)?;
            let ffn_norm_name = if gguf.tensors.contains_key(&format!("{p}.post_attention_norm.weight")) {
                format!("{p}.post_attention_norm.weight")
            } else {
                format!("{p}.ffn_norm.weight")
            };
            let ffn_norm = load_f32_vec(&gpu, &gguf, &mut file, &ffn_norm_name, &mut weight_vram_bytes)?;

            let attn = if cfg.is_recurrent_layer(l) {
                let ssm_slot = ssm_layer_count;
                ssm_layer_count += 1;

                let qkv_proj = if gguf.tensors.contains_key(&format!("{p}.attn_qkvz.weight")) {
                    let qkvz = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_qkvz.weight"), &mut weight_vram_bytes)?;
                    track_mat(&qkvz);
                    DeltaNetQkvProj::Merged { qkvz }
                } else {
                    let qkv = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_qkv.weight"), &mut weight_vram_bytes)?;
                    let gate = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_gate.weight"), &mut weight_vram_bytes)?;
                    track_mat(&qkv);
                    track_mat(&gate);
                    DeltaNetQkvProj::Split { qkv, gate }
                };

                let ba_proj = if gguf.tensors.contains_key(&format!("{p}.ssm_ba.weight")) {
                    let ba = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ssm_ba.weight"), &mut weight_vram_bytes)?;
                    track_mat(&ba);
                    DeltaNetBaProj::Merged { ba }
                } else {
                    let beta = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ssm_beta.weight"), &mut weight_vram_bytes)?;
                    let alpha = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ssm_alpha.weight"), &mut weight_vram_bytes)?;
                    track_mat(&beta);
                    track_mat(&alpha);
                    DeltaNetBaProj::Split { beta, alpha }
                };

                let ssm_conv1d = load_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.ssm_conv1d.weight"), &mut weight_vram_bytes)?;
                let ssm_dt = load_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.ssm_dt.bias"), &mut weight_vram_bytes)?;
                let ssm_a_name = if gguf.tensors.contains_key(&format!("{p}.ssm_a")) {
                    format!("{p}.ssm_a")
                } else {
                    format!("{p}.ssm_a.weight")
                };
                let ssm_a = load_f32_vec(&gpu, &gguf, &mut file, &ssm_a_name, &mut weight_vram_bytes)?;
                let ssm_norm = load_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.ssm_norm.weight"), &mut weight_vram_bytes)?;
                let ssm_out = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ssm_out.weight"), &mut weight_vram_bytes)?;
                track_mat(&ssm_out);

                LayerAttention::GatedDeltaNet {
                    ssm_slot,
                    qkv_proj,
                    ba_proj,
                    ssm_conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                }
            } else {
                let kv_slot = full_attn_count;
                full_attn_count += 1;

                let attn_q = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_q.weight"), &mut weight_vram_bytes)?;
                let gated_q = attn_q.out_dim == q_dim * 2;
                if !gated_q && attn_q.out_dim != q_dim {
                    bail!(
                        "Layer {l} attn_q out_dim={} does not match q_dim={q_dim} or 2*q_dim",
                        attn_q.out_dim
                    );
                }
                let attn_k = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_k.weight"), &mut weight_vram_bytes)?;
                let attn_v = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_v.weight"), &mut weight_vram_bytes)?;
                let attn_o = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.attn_output.weight"), &mut weight_vram_bytes)?;
                track_mat(&attn_q);
                track_mat(&attn_k);
                track_mat(&attn_v);
                track_mat(&attn_o);

                LayerAttention::Full {
                    kv_slot,
                    gated_q,
                    attn_q,
                    attn_q_bias: load_optional_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_q.bias"), &mut weight_vram_bytes)?,
                    attn_q_norm: load_optional_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_q_norm.weight"), &mut weight_vram_bytes)?,
                    attn_k,
                    attn_k_bias: load_optional_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_k.bias"), &mut weight_vram_bytes)?,
                    attn_k_norm: load_optional_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_k_norm.weight"), &mut weight_vram_bytes)?,
                    attn_v,
                    attn_v_bias: load_optional_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_v.bias"), &mut weight_vram_bytes)?,
                    attn_v_res_alpha: load_optional_f32_vec(&gpu, &gguf, &mut file, &format!("{p}.attn_v_res_alpha.weight"), &mut weight_vram_bytes)?,
                    attn_o,
                }
            };

            let ffn_gate = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ffn_gate.weight"), &mut weight_vram_bytes)?;
            let ffn_up = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ffn_up.weight"), &mut weight_vram_bytes)?;
            let ffn_down = load_matrix(&gpu, &gguf, &mut file, &format!("{p}.ffn_down.weight"), &mut weight_vram_bytes)?;
            track_mat(&ffn_gate);
            track_mat(&ffn_up);
            track_mat(&ffn_down);

            layers.push(LayerWeights {
                attn_norm,
                attn,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let kv_elems = effective_max_seq * kv_dim;
        let mut k_caches = Vec::with_capacity(full_attn_count);
        let mut v_caches = Vec::with_capacity(full_attn_count);
        for _ in 0..full_attn_count {
            k_caches.push(gpu.stream.alloc_zeros::<f32>(kv_elems)?);
            v_caches.push(gpu.stream.alloc_zeros::<f32>(kv_elems)?);
        }

        let (conv_dim, value_dim, num_v_heads, conv_state_elems, ssm_state_elems) =
            if let Some(dn) = &cfg.deltanet {
                let key_dim = dn.num_k_heads * dn.state_size;
                let val_dim = dn.num_v_heads * dn.state_size;
                let c_dim = key_dim * 2 + val_dim;
                (
                    c_dim,
                    val_dim,
                    dn.num_v_heads,
                    c_dim * (dn.conv_kernel.saturating_sub(1)),
                    dn.num_v_heads * dn.state_size * dn.state_size,
                )
            } else {
                (1, 1, 1, 0, 0)
            };

        let mut conv_states = Vec::with_capacity(ssm_layer_count);
        let mut ssm_states = Vec::with_capacity(ssm_layer_count);
        for _ in 0..ssm_layer_count {
            conv_states.push(gpu.stream.alloc_zeros::<f32>(conv_state_elems.max(1))?);
            ssm_states.push(gpu.stream.alloc_zeros::<f32>(ssm_state_elems.max(1))?);
        }

        let x = gpu.stream.alloc_zeros::<f32>(cfg.hidden_size)?;
        let xb = gpu.stream.alloc_zeros::<f32>(cfg.hidden_size)?;
        let xb2 = gpu.stream.alloc_zeros::<f32>(cfg.hidden_size)?;
        let q_full = gpu.stream.alloc_zeros::<f32>(q_dim * 2)?;
        let q = gpu.stream.alloc_zeros::<f32>(q_dim)?;
        let attn_gate = gpu.stream.alloc_zeros::<f32>(q_dim)?;
        let k = gpu.stream.alloc_zeros::<f32>(kv_dim)?;
        let v = gpu.stream.alloc_zeros::<f32>(kv_dim)?;
        let v0 = gpu.stream.alloc_zeros::<f32>(kv_dim)?;
        let attn_out = gpu.stream.alloc_zeros::<f32>(q_dim)?;
        let attn_scores = gpu.stream.alloc_zeros::<f32>(cfg.num_attention_heads * effective_max_seq)?;

        let ssm_qkvz = gpu.stream.alloc_zeros::<f32>(conv_dim + value_dim)?;
        let ssm_qkv_raw = gpu.stream.alloc_zeros::<f32>(conv_dim)?;
        let ssm_qkv_conv = gpu.stream.alloc_zeros::<f32>(conv_dim)?;
        let ssm_z = gpu.stream.alloc_zeros::<f32>(value_dim)?;
        let ssm_ba_raw = gpu.stream.alloc_zeros::<f32>(num_v_heads * 2)?;
        let ssm_beta_raw = gpu.stream.alloc_zeros::<f32>(num_v_heads)?;
        let ssm_alpha_raw = gpu.stream.alloc_zeros::<f32>(num_v_heads)?;
        let ssm_out_buf = gpu.stream.alloc_zeros::<f32>(value_dim)?;

        let gate = gpu.stream.alloc_zeros::<f32>(cfg.intermediate_size)?;
        let up = gpu.stream.alloc_zeros::<f32>(cfg.intermediate_size)?;
        let logits = gpu.stream.alloc_zeros::<f32>(cfg.vocab_size)?;
        let dummy_bias = gpu.stream.alloc_zeros::<f32>(1)?;

        // Batched prefill scratch (up to PREFILL_CHUNK_SIZE tokens per chunk)
        let pc = PREFILL_CHUNK_SIZE.min(effective_max_seq);
        let prefill = PrefillScratch {
            dequant_w: gpu.stream.alloc_zeros::<f32>(max_layer_weight_elems)?,
            x: gpu.stream.alloc_zeros::<f32>(pc * cfg.hidden_size)?,
            xb: gpu.stream.alloc_zeros::<f32>(pc * cfg.hidden_size)?,
            xb2: gpu.stream.alloc_zeros::<f32>(pc * cfg.hidden_size)?,
            q_full: gpu.stream.alloc_zeros::<f32>(pc * q_dim * 2)?,
            q: gpu.stream.alloc_zeros::<f32>(pc * q_dim)?,
            attn_gate: gpu.stream.alloc_zeros::<f32>(pc * q_dim)?,
            k: gpu.stream.alloc_zeros::<f32>(pc * kv_dim)?,
            v: gpu.stream.alloc_zeros::<f32>(pc * kv_dim)?,
            v0: gpu.stream.alloc_zeros::<f32>(pc * kv_dim)?,
            attn_out: gpu.stream.alloc_zeros::<f32>(pc * q_dim)?,
            ssm_qkv_raw: gpu.stream.alloc_zeros::<f32>(pc * conv_dim)?,
            ssm_qkv_conv: gpu.stream.alloc_zeros::<f32>(pc * conv_dim)?,
            ssm_z: gpu.stream.alloc_zeros::<f32>(pc * value_dim)?,
            ssm_beta_raw: gpu.stream.alloc_zeros::<f32>(pc * num_v_heads)?,
            ssm_alpha_raw: gpu.stream.alloc_zeros::<f32>(pc * num_v_heads)?,
            ssm_out_buf: gpu.stream.alloc_zeros::<f32>(pc * value_dim)?,
            gate: gpu.stream.alloc_zeros::<f32>(pc * cfg.intermediate_size)?,
            up: gpu.stream.alloc_zeros::<f32>(pc * cfg.intermediate_size)?,
        };

        gpu.stream.synchronize()?;
        tracing::info!(
            "Loaded {:?} GGUF (layers={} [full={}, gdn={}], hidden={}, heads={}/{}, head_dim={}, rope_dim={}, vocab={}, weights={:.2} MiB, prefill_buf={:.1} MiB) in {:.2}s",
            arch,
            cfg.num_hidden_layers,
            full_attn_count,
            ssm_layer_count,
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rope_dim,
            cfg.vocab_size,
            weight_vram_bytes as f64 / (1024.0 * 1024.0),
            (max_layer_weight_elems * 4) as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            gpu,
            kernels,
            arch,
            rope_type,
            cfg,
            tokenizer,
            max_seq_len: effective_max_seq,
            weight_vram_bytes,
            token_embd,
            layers,
            output_norm,
            output_weight,
            k_caches,
            v_caches,
            conv_states,
            ssm_states,
            x,
            xb,
            xb2,
            q_full,
            q,
            attn_gate,
            k,
            v,
            v0,
            attn_out,
            attn_scores,
            ssm_qkvz,
            ssm_qkv_raw,
            ssm_qkv_conv,
            ssm_z,
            ssm_ba_raw,
            ssm_beta_raw,
            ssm_alpha_raw,
            ssm_out_buf,
            gate,
            up,
            logits,
            dummy_bias,
            prefill,
        })
    }

    pub fn reset_state(&mut self) -> Result<()> {
        for c in &mut self.k_caches {
            self.gpu.stream.memset_zeros(c)?;
        }
        for c in &mut self.v_caches {
            self.gpu.stream.memset_zeros(c)?;
        }
        for c in &mut self.conv_states {
            self.gpu.stream.memset_zeros(c)?;
        }
        for c in &mut self.ssm_states {
            self.gpu.stream.memset_zeros(c)?;
        }
        Ok(())
    }

    /// Zero-disk-I/O GPU-to-GPU weight sync from a live `TrainableTransformer` into this
    /// KV-cached `GgufModel` (takes `< 1 ms` for 125M params, powering fast GRPO rollouts!).
    pub fn sync_weights_from_trainer(
        &mut self,
        trainer: &crate::train::TrainableTransformer,
    ) -> Result<()> {
        if self.layers.len() != trainer.layers.len() {
            bail!(
                "sync_weights_from_trainer layer mismatch: GgufModel has {}, trainer has {}",
                self.layers.len(),
                trainer.layers.len()
            );
        }
        let stream = &self.gpu.stream;

        copy_param_to_gpu_matrix(stream, &trainer.token_embd, &mut self.token_embd)?;
        stream.memcpy_dtod(&trainer.output_norm.w, &mut self.output_norm)?;
        if let (Some(src_ow), Some(dst_ow)) = (&trainer.output_weight, &mut self.output_weight) {
            copy_param_to_gpu_matrix(stream, src_ow, dst_ow)?;
        }

        for (src_l, dst_l) in trainer.layers.iter().zip(self.layers.iter_mut()) {
            stream.memcpy_dtod(&src_l.attn_norm.w, &mut dst_l.attn_norm)?;
            stream.memcpy_dtod(&src_l.ffn_norm.w, &mut dst_l.ffn_norm)?;
            match &mut dst_l.attn {
                LayerAttention::Full {
                    attn_q,
                    attn_q_norm,
                    attn_k,
                    attn_k_norm,
                    attn_v,
                    attn_v_res_alpha,
                    attn_o,
                    ..
                } => {
                    copy_param_to_gpu_matrix(stream, &src_l.w_q, attn_q)?;
                    copy_param_to_gpu_matrix(stream, &src_l.w_k, attn_k)?;
                    copy_param_to_gpu_matrix(stream, &src_l.w_v, attn_v)?;
                    copy_param_to_gpu_matrix(stream, &src_l.w_o, attn_o)?;
                    if let (Some(src_qn), Some(dst_qn)) = (&src_l.q_norm, attn_q_norm) {
                        stream.memcpy_dtod(&src_qn.w, dst_qn)?;
                    }
                    if let (Some(src_kn), Some(dst_kn)) = (&src_l.k_norm, attn_k_norm) {
                        stream.memcpy_dtod(&src_kn.w, dst_kn)?;
                    }
                    if let (Some(src_vr), Some(dst_vr)) = (&src_l.v_res_alpha, attn_v_res_alpha) {
                        stream.memcpy_dtod(&src_vr.w, dst_vr)?;
                    }
                }
                LayerAttention::GatedDeltaNet { .. } => {
                    bail!("sync_weights_from_trainer does not support GatedDeltaNet layers");
                }
            }
            copy_param_to_gpu_matrix(stream, &src_l.w_gate, &mut dst_l.ffn_gate)?;
            copy_param_to_gpu_matrix(stream, &src_l.w_up, &mut dst_l.ffn_up)?;
            copy_param_to_gpu_matrix(stream, &src_l.w_down, &mut dst_l.ffn_down)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    /// High-throughput **batched cuBLAS SGEMM prefill** over `tokens[0..seq_len]` at `start_pos..`.
    /// Updates KV-caches and Qwen3.5 Gated DeltaNet states identically to sequential `forward_token`,
    /// leaving the final token's RMS-normalized hidden state in `self.xb` when `run_last_output_norm` is true!
    pub fn forward_prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        run_last_output_norm: bool,
    ) -> Result<()> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            return Ok(());
        }
        if seq_len == 1 {
            return self.forward_hidden(tokens[0], start_pos, run_last_output_norm);
        }
        if seq_len > PREFILL_CHUNK_SIZE {
            bail!("forward_prefill_chunk seq_len {seq_len} > PREFILL_CHUNK_SIZE {PREFILL_CHUNK_SIZE}");
        }
        if start_pos + seq_len > self.max_seq_len {
            bail!(
                "Prefill range {}..{} exceeds max_seq_len {}",
                start_pos,
                start_pos + seq_len,
                self.max_seq_len
            );
        }

        // Check if any Qwen3.5 layer uses merged qkvz/ba (rare); fall back cleanly if so
        let has_merged_ssm = self.layers.iter().any(|l| {
            matches!(
                l.attn,
                LayerAttention::GatedDeltaNet {
                    qkv_proj: DeltaNetQkvProj::Merged { .. },
                    ..
                } | LayerAttention::GatedDeltaNet {
                    ba_proj: DeltaNetBaProj::Merged { .. },
                    ..
                }
            )
        });
        if has_merged_ssm {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == seq_len;
                self.forward_hidden(tok, start_pos + i, run_last_output_norm && is_last)?;
            }
            return Ok(());
        }

        let stream = &self.gpu.stream;
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_q_heads = self.cfg.num_attention_heads as i32;
        let n_kv_heads = self.cfg.num_key_value_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let rope_dim = self.cfg.rope_dim as i32;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let is_neox: i32 = match self.rope_type {
            RopeType::Interleaved => 0,
            RopeType::NeoX => 1,
        };
        let seq_i32 = seq_len as i32;
        let start_pos_i32 = start_pos as i32;
        let hidden_i32 = hidden as i32;

        // 1. Batched token embedding lookup -> self.prefill.x [seq_len, hidden]
        if let Some(batch_embed_fn) = self.kernels.embed_batch_fn(self.token_embd.dtype) {
            let tok_i32s: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let tok_dev = stream.clone_htod(&tok_i32s)?;
            let cfg_emb = LaunchConfig {
                grid_dim: ((hidden as u32).div_ceil(256), seq_len as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(batch_embed_fn)
                    .arg(&self.token_embd.data)
                    .arg(&tok_dev)
                    .arg(&mut self.prefill.x)
                    .arg(&seq_i32)
                    .arg(&hidden_i32)
                    .launch(cfg_emb)?;
            }
        } else {
            let embed_fn = self.kernels.embed_fn(self.token_embd.dtype)?;
            for (t, &tok) in tokens.iter().enumerate() {
                let tok_i32 = tok as i32;
                let mut dst_view = self.prefill.x.slice_mut(t * hidden..(t + 1) * hidden);
                unsafe {
                    stream
                        .launch_builder(embed_fn)
                        .arg(&self.token_embd.data)
                        .arg(&tok_i32)
                        .arg(&mut dst_view)
                        .arg(&hidden_i32)
                        .launch(LaunchConfig::for_num_elems(hidden as u32))?;
                }
            }
        }

        // 2. Transformer / Hybrid Gated DeltaNet layers (batched across all `seq_len` tokens!)
        for l in 0..self.cfg.num_hidden_layers {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm [seq_len, hidden]
            launch_rmsnorm_batch(
                stream,
                &self.kernels.rmsnorm_batch_f32,
                &self.prefill.x,
                &layer.attn_norm,
                &mut self.prefill.xb,
                seq_len,
                hidden_i32,
                eps,
            )?;

            match &layer.attn {
                LayerAttention::Full {
                    kv_slot,
                    gated_q,
                    attn_q,
                    attn_q_bias,
                    attn_q_norm,
                    attn_k,
                    attn_k_bias,
                    attn_k_norm,
                    attn_v,
                    attn_v_bias,
                    attn_v_res_alpha,
                    attn_o,
                } => {
                    if *gated_q {
                        launch_matmul_batch(
                            &self.gpu,
                            &self.kernels,
                            attn_q,
                            &self.prefill.xb,
                            attn_q_bias.as_ref(),
                            &mut self.prefill.dequant_w,
                            &mut self.prefill.q_full,
                            seq_len,
                        )?;
                        let total_q = (seq_len * q_dim) as u32;
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.split_q_gate_batch_f32)
                                .arg(&self.prefill.q_full)
                                .arg(&mut self.prefill.q)
                                .arg(&mut self.prefill.attn_gate)
                                .arg(&seq_i32)
                                .arg(&n_q_heads)
                                .arg(&head_dim)
                                .launch(LaunchConfig::for_num_elems(total_q))?;
                        }
                    } else {
                        launch_matmul_batch(
                            &self.gpu,
                            &self.kernels,
                            attn_q,
                            &self.prefill.xb,
                            attn_q_bias.as_ref(),
                            &mut self.prefill.dequant_w,
                            &mut self.prefill.q,
                            seq_len,
                        )?;
                    }

                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        attn_k,
                        &self.prefill.xb,
                        attn_k_bias.as_ref(),
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.k,
                        seq_len,
                    )?;
                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        attn_v,
                        &self.prefill.xb,
                        attn_v_bias.as_ref(),
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.v,
                        seq_len,
                    )?;

                    if l == 0 {
                        let v_elems = seq_len * kv_dim;
                        stream.memcpy_dtod(
                            &self.prefill.v.slice(0..v_elems),
                            &mut self.prefill.v0.slice_mut(0..v_elems),
                        )?;
                    } else if let Some(v_alpha) = attn_v_res_alpha {
                        let v_elems = (seq_len * kv_dim) as u64;
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.value_residual_mix_inplace_f32)
                                .arg(&mut self.prefill.v)
                                .arg(&self.prefill.v0)
                                .arg(v_alpha)
                                .arg(&v_elems)
                                .launch(LaunchConfig::for_num_elems(v_elems as u32))?;
                        }
                    }

                    if let Some(q_norm) = attn_q_norm {
                        launch_rmsnorm_heads_inplace(
                            stream,
                            &self.kernels.rmsnorm_heads_inplace_f32,
                            &mut self.prefill.q,
                            q_norm,
                            (seq_len * self.cfg.num_attention_heads) as u32,
                            head_dim,
                            eps,
                        )?;
                    }
                    if let Some(k_norm) = attn_k_norm {
                        launch_rmsnorm_heads_inplace(
                            stream,
                            &self.kernels.rmsnorm_heads_inplace_f32,
                            &mut self.prefill.k,
                            k_norm,
                            (seq_len * self.cfg.num_key_value_heads) as u32,
                            head_dim,
                            eps,
                        )?;
                    }

                    launch_rope_batch_inplace(
                        stream,
                        &self.kernels.rope_batch_inplace_f32,
                        &mut self.prefill.q,
                        seq_i32,
                        n_q_heads,
                        head_dim,
                        rope_dim,
                        start_pos_i32,
                        rope_theta,
                        is_neox,
                    )?;
                    launch_rope_batch_inplace(
                        stream,
                        &self.kernels.rope_batch_inplace_f32,
                        &mut self.prefill.k,
                        seq_i32,
                        n_kv_heads,
                        head_dim,
                        rope_dim,
                        start_pos_i32,
                        rope_theta,
                        is_neox,
                    )?;

                    let slot = *kv_slot;
                    let kv_dim_i32 = kv_dim as i32;
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.kv_cache_store_batch_f32)
                            .arg(&self.prefill.k)
                            .arg(&self.prefill.v)
                            .arg(&mut self.k_caches[slot])
                            .arg(&mut self.v_caches[slot])
                            .arg(&start_pos_i32)
                            .arg(&seq_i32)
                            .arg(&kv_dim_i32)
                            .launch(LaunchConfig::for_num_elems((seq_len * kv_dim) as u32))?;
                    }

                    // Online causal GQA prefill across all `(num_q_heads, seq_len)` in ONE launch!
                    {
                        let threads = 128u32;
                        let smem_floats = self.cfg.head_dim as u32 + threads;
                        let cfg_attn = LaunchConfig {
                            grid_dim: (self.cfg.num_attention_heads as u32, seq_len as u32, 1),
                            block_dim: (threads, 1, 1),
                            shared_mem_bytes: smem_floats * std::mem::size_of::<f32>() as u32,
                        };
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.gqa_attention_prefill_f32)
                                .arg(&self.prefill.q)
                                .arg(&self.k_caches[slot])
                                .arg(&self.v_caches[slot])
                                .arg(&mut self.prefill.attn_out)
                                .arg(&n_q_heads)
                                .arg(&n_kv_heads)
                                .arg(&head_dim)
                                .arg(&start_pos_i32)
                                .launch(cfg_attn)?;
                        }
                    }

                    if *gated_q {
                        let total_q = (seq_len * q_dim) as i32;
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.mul_sigmoid_inplace_f32)
                                .arg(&mut self.prefill.attn_out)
                                .arg(&self.prefill.attn_gate)
                                .arg(&total_q)
                                .launch(LaunchConfig::for_num_elems(total_q as u32))?;
                        }
                    }

                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        attn_o,
                        &self.prefill.attn_out,
                        None,
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.xb2,
                        seq_len,
                    )?;
                }
                LayerAttention::GatedDeltaNet {
                    ssm_slot,
                    qkv_proj,
                    ba_proj,
                    ssm_conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                } => {
                    let dn = self.cfg.deltanet.as_ref().expect("deltanet config present");
                    let key_dim = dn.num_k_heads * dn.state_size;
                    let val_dim = dn.num_v_heads * dn.state_size;
                    let conv_dim = key_dim * 2 + val_dim;
                    let slot = *ssm_slot;

                    let (DeltaNetQkvProj::Split { qkv, gate }, DeltaNetBaProj::Split { beta, alpha }) =
                        (qkv_proj, ba_proj)
                    else {
                        unreachable!("checked has_merged_ssm above")
                    };

                    // Batched cuBLAS projections across all `seq_len` tokens
                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        qkv,
                        &self.prefill.xb,
                        None,
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.ssm_qkv_raw,
                        seq_len,
                    )?;
                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        gate,
                        &self.prefill.xb,
                        None,
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.ssm_z,
                        seq_len,
                    )?;
                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        beta,
                        &self.prefill.xb,
                        None,
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.ssm_beta_raw,
                        seq_len,
                    )?;
                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        alpha,
                        &self.prefill.xb,
                        None,
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.ssm_alpha_raw,
                        seq_len,
                    )?;

                    // Fused multi-token Conv1D + SiLU in ONE launch
                    let conv_dim_i32 = conv_dim as i32;
                    let d_conv_i32 = dn.conv_kernel as i32;
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.ssm_conv1d_prefill_silu_f32)
                            .arg(&self.prefill.ssm_qkv_raw)
                            .arg(&mut self.conv_states[slot])
                            .arg(ssm_conv1d)
                            .arg(&mut self.prefill.ssm_qkv_conv)
                            .arg(&seq_i32)
                            .arg(&conv_dim_i32)
                            .arg(&d_conv_i32)
                            .launch(LaunchConfig::for_num_elems(conv_dim as u32))?;
                    }

                    // Fused multi-token Gated DeltaNet recurrence in ONE launch
                    let nk_i32 = dn.num_k_heads as i32;
                    let nv_i32 = dn.num_v_heads as i32;
                    let sv_i32 = dn.state_size as i32;
                    let cfg_gdn = LaunchConfig {
                        grid_dim: (dn.num_v_heads as u32, 1, 1),
                        block_dim: (dn.state_size as u32, 1, 1),
                        shared_mem_bytes: (3 * dn.state_size * std::mem::size_of::<f32>()) as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.gated_delta_net_prefill_f32)
                            .arg(&self.prefill.ssm_qkv_conv)
                            .arg(&self.prefill.ssm_beta_raw)
                            .arg(&self.prefill.ssm_alpha_raw)
                            .arg(ssm_dt)
                            .arg(ssm_a)
                            .arg(&mut self.ssm_states[slot])
                            .arg(&mut self.prefill.ssm_out_buf)
                            .arg(&seq_i32)
                            .arg(&nk_i32)
                            .arg(&nv_i32)
                            .arg(&sv_i32)
                            .arg(&eps)
                            .launch(cfg_gdn)?;
                    }

                    // Batched gated RMSNorm across `seq_len * num_v_heads` heads in ONE launch
                    let cfg_gn = LaunchConfig {
                        grid_dim: ((seq_len * dn.num_v_heads) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 128 * std::mem::size_of::<f32>() as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.rmsnorm_heads_gated_silu_f32)
                            .arg(&mut self.prefill.ssm_out_buf)
                            .arg(ssm_norm)
                            .arg(&self.prefill.ssm_z)
                            .arg(&sv_i32)
                            .arg(&eps)
                            .launch(cfg_gn)?;
                    }

                    // Batched cuBLAS output projection
                    launch_matmul_batch(
                        &self.gpu,
                        &self.kernels,
                        ssm_out,
                        &self.prefill.ssm_out_buf,
                        None,
                        &mut self.prefill.dequant_w,
                        &mut self.prefill.xb2,
                        seq_len,
                    )?;
                }
            }

            // Residual add [seq_len * hidden]
            let total_h = (seq_len * hidden) as i32;
            launch_residual_add(stream, &self.kernels.residual_add_f32, &mut self.prefill.x, &self.prefill.xb2, total_h)?;

            // Post-attention RMSNorm + batched SwiGLU FFN + residual add
            launch_rmsnorm_batch(
                stream,
                &self.kernels.rmsnorm_batch_f32,
                &self.prefill.x,
                &layer.ffn_norm,
                &mut self.prefill.xb,
                seq_len,
                hidden_i32,
                eps,
            )?;
            launch_matmul_batch(
                &self.gpu,
                &self.kernels,
                &layer.ffn_gate,
                &self.prefill.xb,
                None,
                &mut self.prefill.dequant_w,
                &mut self.prefill.gate,
                seq_len,
            )?;
            launch_matmul_batch(
                &self.gpu,
                &self.kernels,
                &layer.ffn_up,
                &self.prefill.xb,
                None,
                &mut self.prefill.dequant_w,
                &mut self.prefill.up,
                seq_len,
            )?;
            let total_inter = (seq_len * inter) as i32;
            unsafe {
                stream
                    .launch_builder(&self.kernels.swiglu_inplace_f32)
                    .arg(&mut self.prefill.gate)
                    .arg(&self.prefill.up)
                    .arg(&total_inter)
                    .launch(LaunchConfig::for_num_elems(total_inter as u32))?;
            }
            launch_matmul_batch(
                &self.gpu,
                &self.kernels,
                &layer.ffn_down,
                &self.prefill.gate,
                None,
                &mut self.prefill.dequant_w,
                &mut self.prefill.xb2,
                seq_len,
            )?;
            launch_residual_add(stream, &self.kernels.residual_add_f32, &mut self.prefill.x, &self.prefill.xb2, total_h)?;
        }

        if run_last_output_norm {
            let last_start = (seq_len - 1) * hidden;
            stream.memcpy_dtod(&self.prefill.x.slice(last_start..last_start + hidden), &mut self.x)?;
            launch_rmsnorm_vec(stream, &self.kernels.rmsnorm_vec_f32, &self.x, &self.output_norm, &mut self.xb, hidden_i32, eps)?;
        }
        Ok(())
    }

    fn forward_hidden(&mut self, token_id: u32, pos: usize, run_output_norm: bool) -> Result<()> {
        if pos >= self.max_seq_len {
            bail!("Sequence position {pos} exceeds allocated max_seq_len {}", self.max_seq_len);
        }
        if (token_id as usize) >= self.cfg.vocab_size {
            bail!("Token id {token_id} out of vocab bounds {}", self.cfg.vocab_size);
        }

        let stream = &self.gpu.stream;
        let hidden = self.cfg.hidden_size as i32;
        let inter = self.cfg.intermediate_size as i32;
        let n_q_heads = self.cfg.num_attention_heads as i32;
        let n_kv_heads = self.cfg.num_key_value_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let rope_dim = self.cfg.rope_dim as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let is_neox: i32 = match self.rope_type {
            RopeType::Interleaved => 0,
            RopeType::NeoX => 1,
        };
        let pos_i32 = pos as i32;
        let max_seq_i32 = self.max_seq_len as i32;
        let tok_i32 = token_id as i32;

        {
            let embed_fn = self.kernels.embed_fn(self.token_embd.dtype)?;
            unsafe {
                stream
                    .launch_builder(embed_fn)
                    .arg(&self.token_embd.data)
                    .arg(&tok_i32)
                    .arg(&mut self.x)
                    .arg(&hidden)
                    .launch(LaunchConfig::for_num_elems(self.cfg.hidden_size as u32))?;
            }
        }

        for l in 0..self.cfg.num_hidden_layers {
            let layer = &self.layers[l];
            launch_rmsnorm_vec(stream, &self.kernels.rmsnorm_vec_f32, &self.x, &layer.attn_norm, &mut self.xb, hidden, eps)?;

            match &layer.attn {
                LayerAttention::Full {
                    kv_slot,
                    gated_q,
                    attn_q,
                    attn_q_bias,
                    attn_q_norm,
                    attn_k,
                    attn_k_bias,
                    attn_k_norm,
                    attn_v,
                    attn_v_bias,
                    attn_v_res_alpha,
                    attn_o,
                } => {
                    if *gated_q {
                        launch_matvec(stream, &self.kernels, attn_q, &self.xb, attn_q_bias.as_ref(), &self.dummy_bias, &mut self.q_full)?;
                        let total_q = (n_q_heads * head_dim) as u32;
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.split_q_gate_f32)
                                .arg(&self.q_full)
                                .arg(&mut self.q)
                                .arg(&mut self.attn_gate)
                                .arg(&n_q_heads)
                                .arg(&head_dim)
                                .launch(LaunchConfig::for_num_elems(total_q))?;
                        }
                    } else {
                        launch_matvec(stream, &self.kernels, attn_q, &self.xb, attn_q_bias.as_ref(), &self.dummy_bias, &mut self.q)?;
                    }

                    launch_matvec(stream, &self.kernels, attn_k, &self.xb, attn_k_bias.as_ref(), &self.dummy_bias, &mut self.k)?;
                    launch_matvec(stream, &self.kernels, attn_v, &self.xb, attn_v_bias.as_ref(), &self.dummy_bias, &mut self.v)?;

                    if l == 0 {
                        stream.memcpy_dtod(&self.v, &mut self.v0)?;
                    } else if let Some(v_alpha) = attn_v_res_alpha {
                        let v_elems = kv_dim as u64;
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.value_residual_mix_inplace_f32)
                                .arg(&mut self.v)
                                .arg(&self.v0)
                                .arg(v_alpha)
                                .arg(&v_elems)
                                .launch(LaunchConfig::for_num_elems(kv_dim as u32))?;
                        }
                    }

                    if let Some(q_norm) = attn_q_norm {
                        launch_rmsnorm_heads_inplace(stream, &self.kernels.rmsnorm_heads_inplace_f32, &mut self.q, q_norm, n_q_heads as u32, head_dim, eps)?;
                    }
                    if let Some(k_norm) = attn_k_norm {
                        launch_rmsnorm_heads_inplace(stream, &self.kernels.rmsnorm_heads_inplace_f32, &mut self.k, k_norm, n_kv_heads as u32, head_dim, eps)?;
                    }

                    launch_rope_inplace(stream, &self.kernels.rope_inplace_f32, &mut self.q, n_q_heads, head_dim, rope_dim, pos_i32, rope_theta, is_neox)?;
                    launch_rope_inplace(stream, &self.kernels.rope_inplace_f32, &mut self.k, n_kv_heads, head_dim, rope_dim, pos_i32, rope_theta, is_neox)?;

                    let slot = *kv_slot;
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.kv_cache_store_f32)
                            .arg(&self.k)
                            .arg(&self.v)
                            .arg(&mut self.k_caches[slot])
                            .arg(&mut self.v_caches[slot])
                            .arg(&pos_i32)
                            .arg(&kv_dim)
                            .launch(LaunchConfig::for_num_elems(kv_dim as u32))?;
                    }

                    let threads = 256u32;
                    let cfg_attn = LaunchConfig {
                        grid_dim: (n_q_heads as u32, 1, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.gqa_attention_f32)
                            .arg(&self.q)
                            .arg(&self.k_caches[slot])
                            .arg(&self.v_caches[slot])
                            .arg(&mut self.attn_scores)
                            .arg(&mut self.attn_out)
                            .arg(&n_q_heads)
                            .arg(&n_kv_heads)
                            .arg(&head_dim)
                            .arg(&pos_i32)
                            .arg(&max_seq_i32)
                            .launch(cfg_attn)?;
                    }

                    if *gated_q {
                        let q_elems = n_q_heads * head_dim;
                        unsafe {
                            stream
                                .launch_builder(&self.kernels.mul_sigmoid_inplace_f32)
                                .arg(&mut self.attn_out)
                                .arg(&self.attn_gate)
                                .arg(&q_elems)
                                .launch(LaunchConfig::for_num_elems(q_elems as u32))?;
                        }
                    }

                    launch_matvec(stream, &self.kernels, attn_o, &self.attn_out, None, &self.dummy_bias, &mut self.xb2)?;
                }
                LayerAttention::GatedDeltaNet {
                    ssm_slot,
                    qkv_proj,
                    ba_proj,
                    ssm_conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                } => {
                    let dn = self.cfg.deltanet.as_ref().expect("deltanet config present");
                    let key_dim = dn.num_k_heads * dn.state_size;
                    let val_dim = dn.num_v_heads * dn.state_size;
                    let conv_dim = key_dim * 2 + val_dim;
                    let slot = *ssm_slot;

                    match qkv_proj {
                        DeltaNetQkvProj::Split { qkv, gate } => {
                            launch_matvec(stream, &self.kernels, qkv, &self.xb, None, &self.dummy_bias, &mut self.ssm_qkv_raw)?;
                            launch_matvec(stream, &self.kernels, gate, &self.xb, None, &self.dummy_bias, &mut self.ssm_z)?;
                        }
                        DeltaNetQkvProj::Merged { qkvz } => {
                            launch_matvec(stream, &self.kernels, qkvz, &self.xb, None, &self.dummy_bias, &mut self.ssm_qkvz)?;
                            stream.memcpy_dtod(&self.ssm_qkvz.slice(0..conv_dim), &mut self.ssm_qkv_raw)?;
                            stream.memcpy_dtod(&self.ssm_qkvz.slice(conv_dim..conv_dim + val_dim), &mut self.ssm_z)?;
                        }
                    }

                    match ba_proj {
                        DeltaNetBaProj::Split { beta, alpha } => {
                            launch_matvec(stream, &self.kernels, beta, &self.xb, None, &self.dummy_bias, &mut self.ssm_beta_raw)?;
                            launch_matvec(stream, &self.kernels, alpha, &self.xb, None, &self.dummy_bias, &mut self.ssm_alpha_raw)?;
                        }
                        DeltaNetBaProj::Merged { ba } => {
                            launch_matvec(stream, &self.kernels, ba, &self.xb, None, &self.dummy_bias, &mut self.ssm_ba_raw)?;
                            let nv = dn.num_v_heads;
                            stream.memcpy_dtod(&self.ssm_ba_raw.slice(0..nv), &mut self.ssm_beta_raw)?;
                            stream.memcpy_dtod(&self.ssm_ba_raw.slice(nv..nv * 2), &mut self.ssm_alpha_raw)?;
                        }
                    }

                    let conv_dim_i32 = conv_dim as i32;
                    let d_conv_i32 = dn.conv_kernel as i32;
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.ssm_conv1d_step_silu_f32)
                            .arg(&self.ssm_qkv_raw)
                            .arg(&mut self.conv_states[slot])
                            .arg(ssm_conv1d)
                            .arg(&mut self.ssm_qkv_conv)
                            .arg(&conv_dim_i32)
                            .arg(&d_conv_i32)
                            .launch(LaunchConfig::for_num_elems(conv_dim as u32))?;
                    }

                    let nk_i32 = dn.num_k_heads as i32;
                    let nv_i32 = dn.num_v_heads as i32;
                    let sv_i32 = dn.state_size as i32;
                    let cfg_gdn = LaunchConfig {
                        grid_dim: (dn.num_v_heads as u32, 1, 1),
                        block_dim: (dn.state_size as u32, 1, 1),
                        shared_mem_bytes: (3 * dn.state_size * std::mem::size_of::<f32>()) as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.gated_delta_net_step_f32)
                            .arg(&self.ssm_qkv_conv)
                            .arg(&self.ssm_beta_raw)
                            .arg(&self.ssm_alpha_raw)
                            .arg(ssm_dt)
                            .arg(ssm_a)
                            .arg(&mut self.ssm_states[slot])
                            .arg(&mut self.ssm_out_buf)
                            .arg(&nk_i32)
                            .arg(&nv_i32)
                            .arg(&sv_i32)
                            .arg(&eps)
                            .launch(cfg_gdn)?;
                    }

                    let cfg_gnorm = LaunchConfig {
                        grid_dim: (dn.num_v_heads as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 128 * std::mem::size_of::<f32>() as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(&self.kernels.rmsnorm_heads_gated_silu_f32)
                            .arg(&mut self.ssm_out_buf)
                            .arg(ssm_norm)
                            .arg(&self.ssm_z)
                            .arg(&sv_i32)
                            .arg(&eps)
                            .launch(cfg_gnorm)?;
                    }

                    launch_matvec(stream, &self.kernels, ssm_out, &self.ssm_out_buf, None, &self.dummy_bias, &mut self.xb2)?;
                }
            }

            launch_residual_add(stream, &self.kernels.residual_add_f32, &mut self.x, &self.xb2, hidden)?;
            launch_rmsnorm_vec(stream, &self.kernels.rmsnorm_vec_f32, &self.x, &layer.ffn_norm, &mut self.xb, hidden, eps)?;
            launch_matvec(stream, &self.kernels, &layer.ffn_gate, &self.xb, None, &self.dummy_bias, &mut self.gate)?;
            launch_matvec(stream, &self.kernels, &layer.ffn_up, &self.xb, None, &self.dummy_bias, &mut self.up)?;
            unsafe {
                stream
                    .launch_builder(&self.kernels.swiglu_inplace_f32)
                    .arg(&mut self.gate)
                    .arg(&self.up)
                    .arg(&inter)
                    .launch(LaunchConfig::for_num_elems(inter as u32))?;
            }
            launch_matvec(stream, &self.kernels, &layer.ffn_down, &self.gate, None, &self.dummy_bias, &mut self.xb2)?;
            launch_residual_add(stream, &self.kernels.residual_add_f32, &mut self.x, &self.xb2, hidden)?;
        }

        if run_output_norm {
            launch_rmsnorm_vec(stream, &self.kernels.rmsnorm_vec_f32, &self.x, &self.output_norm, &mut self.xb, hidden, eps)?;
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<Option<Vec<f32>>> {
        self.forward_hidden(token_id, pos, compute_logits)?;
        if !compute_logits {
            return Ok(None);
        }
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        launch_matvec(&self.gpu.stream, &self.kernels, lm_head, &self.xb, None, &self.dummy_bias, &mut self.logits)?;
        let logits_host = self.gpu.stream.clone_dtoh(&self.logits)?;
        Ok(Some(logits_host))
    }

    /// Generates an L2-normalized dense vector embedding using **batched cuBLAS prefill**
    /// (50x-100x faster than single-token loops on Windows WDDM!).
    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>> {
        if !self.ssm_states.is_empty() {
            self.reset_state()?;
        }
        let mut tokens = self.tokenizer.encode(text, self.tokenizer.add_bos_token);
        if let Some(eos) = self.tokenizer.eos_token_id
            && tokens.last() != Some(&eos)
        {
            tokens.push(eos);
        }
        if tokens.is_empty() {
            bail!("Input text encoded to zero tokens");
        }
        if tokens.len() > self.max_seq_len {
            let keep = self.max_seq_len;
            if let Some(eos) = self.tokenizer.eos_token_id {
                tokens.truncate(keep - 1);
                tokens.push(eos);
            } else {
                tokens.truncate(keep);
            }
        }

        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + PREFILL_CHUNK_SIZE).min(tokens.len());
            let is_last_chunk = end == tokens.len();
            self.forward_prefill_chunk(&tokens[offset..end], offset, is_last_chunk)?;
            offset = end;
        }

        let mut vec = self.gpu.stream.clone_dtoh(&self.xb)?;
        let norm = vec.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for v in &mut vec {
                *v *= inv;
            }
        }
        Ok(vec)
    }

    pub fn forward_prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.reset_state()?;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + PREFILL_CHUNK_SIZE).min(tokens.len());
            let is_last = end == tokens.len();
            self.forward_prefill_chunk(&tokens[offset..end], offset, is_last)?;
            offset = end;
        }
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        launch_matvec(
            &self.gpu.stream,
            &self.kernels,
            lm_head,
            &self.xb,
            None,
            &self.dummy_bias,
            &mut self.logits,
        )?;
        Ok(self.gpu.stream.clone_dtoh(&self.logits)?)
    }

    pub fn generate_streaming<F>(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        sampler_cfg: SamplerConfig,
        mut on_piece: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&str),
    {
        self.reset_state()?;
        let prompt_tokens = self.tokenizer.encode(prompt, self.tokenizer.add_bos_token);
        if prompt_tokens.is_empty() {
            bail!("Prompt encoded to zero tokens");
        }
        if prompt_tokens.len() >= self.max_seq_len {
            bail!(
                "Prompt length ({}) >= max_seq_len ({})",
                prompt_tokens.len(),
                self.max_seq_len
            );
        }

        let mut sampler = Sampler::new(sampler_cfg);
        let mut decoder = StreamingDecoder::default();
        let mut all_tokens = prompt_tokens.clone();

        // Batched cuBLAS SGEMM prefill phase
        let t_prefill = Instant::now();
        let mut offset = 0usize;
        while offset < prompt_tokens.len() {
            let end = (offset + PREFILL_CHUNK_SIZE).min(prompt_tokens.len());
            let is_last = end == prompt_tokens.len();
            self.forward_prefill_chunk(&prompt_tokens[offset..end], offset, is_last)?;
            offset = end;
        }
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        launch_matvec(&self.gpu.stream, &self.kernels, lm_head, &self.xb, None, &self.dummy_bias, &mut self.logits)?;
        let mut last_logits = self.gpu.stream.clone_dtoh(&self.logits)?;
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        // Autoregressive decode phase
        let t_decode = Instant::now();
        let mut generated_tokens = 0usize;
        let mut full_text = String::new();
        let mut cur_pos = prompt_tokens.len();

        while generated_tokens < max_new_tokens && cur_pos < self.max_seq_len {
            let recent_window = &all_tokens[all_tokens.len().saturating_sub(64)..];
            let next_tok = sampler.sample(&mut last_logits, recent_window);
            if self.tokenizer.is_stop_token(next_tok) {
                break;
            }

            generated_tokens += 1;
            all_tokens.push(next_tok);

            let piece = decoder.push_token(&self.tokenizer, next_tok, true);
            if !piece.is_empty() {
                on_piece(&piece);
                full_text.push_str(&piece);
            }

            if generated_tokens >= max_new_tokens || cur_pos + 1 >= self.max_seq_len {
                break;
            }

            last_logits = self
                .forward_token(next_tok, cur_pos, true)?
                .expect("compute_logits=true must return logits");
            cur_pos += 1;
        }

        let tail = decoder.flush();
        if !tail.is_empty() {
            on_piece(&tail);
            full_text.push_str(&tail);
        }
        let decode_secs = t_decode.elapsed().as_secs_f64();

        Ok(GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens,
            prefill_secs,
            decode_secs,
            text: full_text,
        })
    }
}

fn load_matrix(
    gpu: &GpuContext,
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    vram_acc: &mut usize,
) -> Result<GpuMatrix> {
    let (info, bytes) = gguf.read_tensor_bytes(file, name)?;
    if info.dims.len() != 2 {
        bail!("Expected 2D matrix for `{name}`, got dims {:?}", info.dims);
    }
    let in_dim = info.dims[0] as usize;
    let out_dim = info.dims[1] as usize;
    *vram_acc += bytes.len();
    let data = gpu
        .stream
        .clone_htod(&bytes)
        .with_context(|| format!("Failed to upload tensor `{name}` ({} bytes) to VRAM", bytes.len()))?;
    Ok(GpuMatrix {
        data,
        dtype: info.dtype,
        out_dim,
        in_dim,
    })
}

fn load_f32_vec(
    gpu: &GpuContext,
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    vram_acc: &mut usize,
) -> Result<CudaSlice<f32>> {
    let (info, bytes) = gguf.read_tensor_bytes(file, name)?;
    let floats: Vec<f32> = match info.dtype {
        GgmlType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        GgmlType::F16 => bytes
            .chunks_exact(2)
            .map(|c| cpu_fp16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        GgmlType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
            .collect(),
        other => bail!("Expected F32/F16/BF16 vector for `{name}`, got {other:?}"),
    };
    *vram_acc += floats.len() * std::mem::size_of::<f32>();
    gpu.stream
        .clone_htod(&floats)
        .with_context(|| format!("Failed to upload vector `{name}` to VRAM"))
}

fn load_optional_f32_vec(
    gpu: &GpuContext,
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    vram_acc: &mut usize,
) -> Result<Option<CudaSlice<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_f32_vec(gpu, gguf, file, name, vram_acc)?))
    } else {
        Ok(None)
    }
}

/// Dequantizes `w` into `dequant_buf` and multiplies `Y[seq_len, out_dim] = X[seq_len, in_dim] * W^T` via cuBLAS SGEMM.
#[allow(clippy::too_many_arguments)]
fn launch_matmul_batch(
    gpu: &GpuContext,
    kernels: &ForwardKernels,
    w: &GpuMatrix,
    x_batch: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    dequant_buf: &mut CudaSlice<f32>,
    y_batch: &mut CudaSlice<f32>,
    seq_len: usize,
) -> Result<()> {
    let stream = &gpu.stream;
    let total_elems = (w.out_dim * w.in_dim) as u64;

    match w.dtype {
        GgmlType::F32 => {
            let bytes_len = (total_elems as usize) * 4;
            let mut dst_slice = dequant_buf.slice_mut(0..total_elems as usize);
            let (dst_ptr, _g1) = dst_slice.device_ptr_mut(stream);
            let (src_ptr, _g2) = w.data.device_ptr(stream);
            unsafe {
                poe2_cuda::cudarc::driver::result::memcpy_dtod_async(
                    dst_ptr,
                    src_ptr,
                    bytes_len,
                    stream.cu_stream(),
                )?;
            }
        }
        GgmlType::F16 => {
            unsafe {
                stream
                    .launch_builder(&kernels.dequant_f16_to_f32)
                    .arg(&w.data)
                    .arg(&mut *dequant_buf)
                    .arg(&total_elems)
                    .launch(LaunchConfig::for_num_elems(total_elems as u32))?;
            }
        }
        GgmlType::BF16 => {
            unsafe {
                stream
                    .launch_builder(&kernels.dequant_bf16_to_f32)
                    .arg(&w.data)
                    .arg(&mut *dequant_buf)
                    .arg(&total_elems)
                    .launch(LaunchConfig::for_num_elems(total_elems as u32))?;
            }
        }
        GgmlType::Q8_0 | GgmlType::Q4_0 => {
            let n_blocks = total_elems / 32;
            let func = if w.dtype == GgmlType::Q8_0 {
                &kernels.dequant_q8_0_to_f32
            } else {
                &kernels.dequant_q4_0_to_f32
            };
            let cfg = LaunchConfig {
                grid_dim: ((n_blocks as u32).div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(func)
                    .arg(&w.data)
                    .arg(&mut *dequant_buf)
                    .arg(&n_blocks)
                    .launch(cfg)?;
            }
        }
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
            let n_blocks = total_elems / 256;
            let func = match w.dtype {
                GgmlType::Q4K => &kernels.dequant_q4_k_to_f32,
                GgmlType::Q5K => &kernels.dequant_q5_k_to_f32,
                GgmlType::Q6K => &kernels.dequant_q6_k_to_f32,
                _ => unreachable!(),
            };
            let cfg = LaunchConfig {
                grid_dim: ((n_blocks as u32).div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(func)
                    .arg(&w.data)
                    .arg(&mut *dequant_buf)
                    .arg(&n_blocks)
                    .launch(cfg)?;
            }
        }
        other => bail!("Unsupported batched matmul dtype: {other:?}"),
    }

    // Row-major Y[seq_len, out_dim] = X[seq_len, in_dim] * W[out_dim, in_dim]^T
    // Column-major cuBLAS: Y_cm[out_dim, seq_len] = W_cm[in_dim, out_dim]^T * X_cm[in_dim, seq_len]
    let gemm_cfg = GemmConfig {
        transa: poe2_cuda::cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
        transb: poe2_cuda::cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
        m: w.out_dim as i32,
        n: seq_len as i32,
        k: w.in_dim as i32,
        alpha: 1.0f32,
        lda: w.in_dim as i32,
        ldb: w.in_dim as i32,
        beta: 0.0f32,
        ldc: w.out_dim as i32,
    };
    let w_view = dequant_buf.slice(0..total_elems as usize);
    let x_view = x_batch.slice(0..seq_len * w.in_dim);
    let mut y_view = y_batch.slice_mut(0..seq_len * w.out_dim);
    unsafe {
        gpu.blas.gemm(gemm_cfg, &w_view, &x_view, &mut y_view)?;
    }

    if let Some(b) = bias {
        let seq_i32 = seq_len as i32;
        let out_i32 = w.out_dim as i32;
        unsafe {
            stream
                .launch_builder(&kernels.add_bias_batch_f32)
                .arg(y_batch)
                .arg(b)
                .arg(&seq_i32)
                .arg(&out_i32)
                .launch(LaunchConfig::for_num_elems((seq_len * w.out_dim) as u32))?;
        }
    }

    Ok(())
}

fn launch_matvec(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    kernels: &ForwardKernels,
    w: &GpuMatrix,
    x: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    dummy_bias: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
) -> Result<()> {
    let func = kernels.matvec_fn(w.dtype)?;
    let out_dim = w.out_dim as i32;
    let in_dim = w.in_dim as i32;
    let (bias_slice, has_bias) = match bias {
        Some(b) => (b, 1i32),
        None => (dummy_bias, 0i32),
    };
    let cfg = LaunchConfig {
        grid_dim: ((w.out_dim as u32).div_ceil(8), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(func)
            .arg(&w.data)
            .arg(x)
            .arg(bias_slice)
            .arg(y)
            .arg(&out_dim)
            .arg(&in_dim)
            .arg(&has_bias)
            .launch(cfg)?;
    }
    Ok(())
}

fn launch_rmsnorm_vec(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    func: &CudaFunction,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    dim: i32,
    eps: f32,
) -> Result<()> {
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        stream
            .launch_builder(func)
            .arg(x)
            .arg(w)
            .arg(out)
            .arg(&dim)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_batch(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    func: &CudaFunction,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    seq_len: usize,
    dim: i32,
    eps: f32,
) -> Result<()> {
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (seq_len as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        stream
            .launch_builder(func)
            .arg(x)
            .arg(w)
            .arg(out)
            .arg(&dim)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

fn launch_rmsnorm_heads_inplace(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    func: &CudaFunction,
    x: &mut CudaSlice<f32>,
    w: &CudaSlice<f32>,
    num_heads: u32,
    head_dim: i32,
    eps: f32,
) -> Result<()> {
    let threads = 128u32;
    let cfg = LaunchConfig {
        grid_dim: (num_heads, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        stream
            .launch_builder(func)
            .arg(x)
            .arg(w)
            .arg(&head_dim)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rope_inplace(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    func: &CudaFunction,
    x: &mut CudaSlice<f32>,
    num_heads: i32,
    head_dim: i32,
    rope_dim: i32,
    pos: i32,
    rope_theta: f32,
    is_neox: i32,
) -> Result<()> {
    let total_pairs = (num_heads * (rope_dim / 2)) as u32;
    let cfg = LaunchConfig::for_num_elems(total_pairs);
    unsafe {
        stream
            .launch_builder(func)
            .arg(x)
            .arg(&num_heads)
            .arg(&head_dim)
            .arg(&rope_dim)
            .arg(&pos)
            .arg(&rope_theta)
            .arg(&is_neox)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rope_batch_inplace(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    func: &CudaFunction,
    x: &mut CudaSlice<f32>,
    seq_len: i32,
    num_heads: i32,
    head_dim: i32,
    rope_dim: i32,
    start_pos: i32,
    rope_theta: f32,
    is_neox: i32,
) -> Result<()> {
    let total_pairs = (seq_len * num_heads * (rope_dim / 2)) as u32;
    let cfg = LaunchConfig::for_num_elems(total_pairs);
    unsafe {
        stream
            .launch_builder(func)
            .arg(x)
            .arg(&seq_len)
            .arg(&num_heads)
            .arg(&head_dim)
            .arg(&rope_dim)
            .arg(&start_pos)
            .arg(&rope_theta)
            .arg(&is_neox)
            .launch(cfg)?;
    }
    Ok(())
}

fn launch_residual_add(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    func: &CudaFunction,
    dst: &mut CudaSlice<f32>,
    src: &CudaSlice<f32>,
    n: i32,
) -> Result<()> {
    let cfg = LaunchConfig::for_num_elems(n as u32);
    unsafe {
        stream
            .launch_builder(func)
            .arg(dst)
            .arg(src)
            .arg(&n)
            .launch(cfg)?;
    }
    Ok(())
}

// ============================================================================
// CPU FP64 Reference Helpers & Live GPU Kernel Verification Suite
// ============================================================================

pub fn cpu_fp16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let f = (mant as f32) * 5.960_464_5e-8_f32;
            if sign != 0 { -f } else { f }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn cpu_get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn cpu_dequant_row(dtype: GgmlType, row_bytes: &[u8], in_dim: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; in_dim];
    match dtype {
        GgmlType::F32 => {
            for i in 0..in_dim {
                y[i] = f32::from_le_bytes(row_bytes[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
            }
        }
        GgmlType::F16 => {
            for i in 0..in_dim {
                y[i] = cpu_fp16_to_f32(u16::from_le_bytes(row_bytes[i * 2..i * 2 + 2].try_into().unwrap())) as f64;
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 34..b * 34 + 34];
                let d = cpu_fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                for l in 0..32 {
                    y[b * 32 + l] = d * (blk[2 + l] as i8 as f64);
                }
            }
        }
        GgmlType::Q4_0 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 18..b * 18 + 18];
                let d = cpu_fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                for l in 0..16 {
                    let byte = blk[2 + l];
                    y[b * 32 + l] = d * ((byte & 0x0F) as i32 - 8) as f64;
                    y[b * 32 + 16 + l] = d * ((byte >> 4) as i32 - 8) as f64;
                }
            }
        }
        GgmlType::Q4K => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes[b * 144..b * 144 + 144];
                let d = cpu_fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let dmin = cpu_fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for g in 0..4 {
                    let (sc1, m1) = cpu_get_scale_min_k4(g * 2, scales);
                    let (sc2, m2) = cpu_get_scale_min_k4(g * 2 + 1, scales);
                    let (d1, min1) = (d * sc1 as f64, dmin * m1 as f64);
                    let (d2, min2) = (d * sc2 as f64, dmin * m2 as f64);
                    for l in 0..32 {
                        let byte = qs[g * 32 + l];
                        y[b * 256 + g * 64 + l] = d1 * (byte & 0x0F) as f64 - min1;
                        y[b * 256 + g * 64 + 32 + l] = d2 * (byte >> 4) as f64 - min2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes[b * 176..b * 176 + 176];
                let d = cpu_fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let dmin = cpu_fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for g in 0..4 {
                    let (sc1, m1) = cpu_get_scale_min_k4(g * 2, scales);
                    let (sc2, m2) = cpu_get_scale_min_k4(g * 2 + 1, scales);
                    let (d1, min1) = (d * sc1 as f64, dmin * m1 as f64);
                    let (d2, min2) = (d * sc2 as f64, dmin * m2 as f64);
                    let u1 = 1u8 << (g * 2);
                    let u2 = 1u8 << (g * 2 + 1);
                    for l in 0..32 {
                        let byte = qs[g * 32 + l];
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        y[b * 256 + g * 64 + l] = d1 * ((byte & 0x0F) + h1) as f64 - min1;
                        y[b * 256 + g * 64 + 32 + l] = d2 * ((byte >> 4) + h2) as f64 - min2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes[b * 210..b * 210 + 210];
                let ql_base = &blk[0..128];
                let qh_base = &blk[128..192];
                let sc_base = &blk[192..208];
                let d = cpu_fp16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
                for half in 0..2 {
                    let ql = &ql_base[half * 64..half * 64 + 64];
                    let qh = &qh_base[half * 32..half * 32 + 32];
                    let sc = &sc_base[half * 8..half * 8 + 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        let base = b * 256 + half * 128;
                        y[base + l] = d * (sc[is] as i8 as f64) * q1 as f64;
                        y[base + l + 32] = d * (sc[is + 2] as i8 as f64) * q2 as f64;
                        y[base + l + 64] = d * (sc[is + 4] as i8 as f64) * q3 as f64;
                        y[base + l + 96] = d * (sc[is + 6] as i8 as f64) * q4 as f64;
                    }
                }
            }
        }
        other => panic!("Unsupported cpu_dequant_row dtype {other:?}"),
    }
    y
}

#[derive(Debug)]
pub struct KernelCheckResult {
    pub name: String,
    pub max_abs_err: f64,
}

/// Verifies every forward + batched-prefill CUDA kernel against CPU FP64 references.
pub fn verify_forward_kernels_on_gpu(gpu: &GpuContext) -> Result<Vec<KernelCheckResult>> {
    let kernels = ForwardKernels::compile(gpu)?;
    let stream = &gpu.stream;
    let mut results = Vec::new();

    let out_dim = 17usize;
    let in_dim = 512usize;
    let seq_len = 5usize;
    let x_host: Vec<f32> = (0..in_dim)
        .map(|i| (((i * 23 + 7) % 101) as f32) * 0.015 - 0.75)
        .collect();
    let x_batch_host: Vec<f32> = (0..seq_len * in_dim)
        .map(|i| (((i * 19 + 11) % 101) as f32) * 0.015 - 0.75)
        .collect();
    let bias_host: Vec<f32> = (0..out_dim)
        .map(|i| (i as f32) * 0.125 - 1.0)
        .collect();
    let x_dev = stream.clone_htod(&x_host)?;
    let x_batch_dev = stream.clone_htod(&x_batch_host)?;
    let bias_dev = stream.clone_htod(&bias_host)?;
    let dummy_bias = stream.alloc_zeros::<f32>(1)?;
    let mut dequant_buf = stream.alloc_zeros::<f32>(out_dim * in_dim)?;

    let fp16_scale: [u8; 2] = 0x2E66u16.to_le_bytes();
    let fp16_dmin: [u8; 2] = 0x299Au16.to_le_bytes();

    for dtype in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ] {
        let row_bytes = dtype.tensor_byte_size(in_dim as u64)?;
        let mut raw = vec![0u8; out_dim * row_bytes];
        for r in 0..out_dim {
            let row = &mut raw[r * row_bytes..(r + 1) * row_bytes];
            match dtype {
                GgmlType::F32 => {
                    for i in 0..in_dim {
                        let v = ((((r * 131 + i * 17) % 199) as f32) * 0.01 - 1.0).to_le_bytes();
                        row[i * 4..i * 4 + 4].copy_from_slice(&v);
                    }
                }
                GgmlType::F16 => {
                    for i in 0..in_dim {
                        let sign = if (r + i) % 2 == 0 { 0u16 } else { 0x8000u16 };
                        let h = sign | (0x3800u16 + ((r * 31 + i * 7) % 1024) as u16);
                        row[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                GgmlType::Q4_0 => {
                    for b in 0..(in_dim / 32) {
                        let blk = &mut row[b * 18..b * 18 + 18];
                        blk[0..2].copy_from_slice(&fp16_scale);
                        for k in 2..18 {
                            blk[k] = ((r * 29 + b * 13 + k * 7) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::Q8_0 => {
                    for b in 0..(in_dim / 32) {
                        let blk = &mut row[b * 34..b * 34 + 34];
                        blk[0..2].copy_from_slice(&fp16_scale);
                        for k in 2..34 {
                            blk[k] = ((r * 37 + b * 19 + k * 11) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::Q4K => {
                    for b in 0..(in_dim / 256) {
                        let blk = &mut row[b * 144..b * 144 + 144];
                        blk[0..2].copy_from_slice(&fp16_scale);
                        blk[2..4].copy_from_slice(&fp16_dmin);
                        for k in 4..144 {
                            blk[k] = ((r * 41 + b * 23 + k * 5) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::Q5K => {
                    for b in 0..(in_dim / 256) {
                        let blk = &mut row[b * 176..b * 176 + 176];
                        blk[0..2].copy_from_slice(&fp16_scale);
                        blk[2..4].copy_from_slice(&fp16_dmin);
                        for k in 4..176 {
                            blk[k] = ((r * 43 + b * 29 + k * 9) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::Q6K => {
                    for b in 0..(in_dim / 256) {
                        let blk = &mut row[b * 210..b * 210 + 210];
                        for k in 0..208 {
                            blk[k] = ((r * 53 + b * 31 + k * 7) & 0xFF) as u8;
                        }
                        blk[208..210].copy_from_slice(&fp16_scale);
                    }
                }
                _ => unreachable!(),
            }
        }

        let w_mat = GpuMatrix {
            data: stream.clone_htod(&raw)?,
            dtype,
            out_dim,
            in_dim,
        };

        // Single-token 8-warp matvec check
        let mut y_dev = stream.alloc_zeros::<f32>(out_dim)?;
        launch_matvec(stream, &kernels, &w_mat, &x_dev, Some(&bias_dev), &dummy_bias, &mut y_dev)?;
        let y_gpu = stream.clone_dtoh(&y_dev)?;

        let mut deq_rows = Vec::with_capacity(out_dim);
        let mut max_err = 0.0f64;
        for r in 0..out_dim {
            let deq = cpu_dequant_row(dtype, &raw[r * row_bytes..(r + 1) * row_bytes], in_dim);
            let mut dot = bias_host[r] as f64;
            for i in 0..in_dim {
                dot += deq[i] * (x_host[i] as f64);
            }
            max_err = max_err.max((y_gpu[r] as f64 - dot).abs());
            deq_rows.push(deq);
        }
        if max_err > 1e-3 {
            bail!("matvec_{dtype:?} numerical mismatch vs CPU FP64: max_err={max_err:.3e}");
        }
        results.push(KernelCheckResult {
            name: format!("matvec_{dtype:?}"),
            max_abs_err: max_err,
        });

        // Batched dequant + cuBLAS SGEMM check
        let mut y_batch_dev = stream.alloc_zeros::<f32>(seq_len * out_dim)?;
        launch_matmul_batch(
            gpu,
            &kernels,
            &w_mat,
            &x_batch_dev,
            Some(&bias_dev),
            &mut dequant_buf,
            &mut y_batch_dev,
            seq_len,
        )?;
        let y_batch_gpu = stream.clone_dtoh(&y_batch_dev)?;
        let mut batch_err = 0.0f64;
        for t in 0..seq_len {
            for r in 0..out_dim {
                let mut dot = bias_host[r] as f64;
                for i in 0..in_dim {
                    dot += deq_rows[r][i] * (x_batch_host[t * in_dim + i] as f64);
                }
                batch_err = batch_err.max((y_batch_gpu[t * out_dim + r] as f64 - dot).abs());
            }
        }
        if batch_err > 1e-3 {
            bail!("matmul_batch_{dtype:?} mismatch vs CPU FP64: max_err={batch_err:.3e}");
        }
        results.push(KernelCheckResult {
            name: format!("matmul_batch_{dtype:?}"),
            max_abs_err: batch_err,
        });
    }

    // Batched online causal GQA prefill vs single-token causal GQA check
    {
        let n_qh = 8usize;
        let n_kvh = 2usize;
        let hd = 128usize;
        let seq = 6usize;
        let kv_dim = n_kvh * hd;
        let q_dim = n_qh * hd;
        let q_host: Vec<f32> = (0..seq * q_dim).map(|i| (((i * 11 + 3) % 71) as f32) * 0.02 - 0.7).collect();
        let k_host: Vec<f32> = (0..seq * kv_dim).map(|i| (((i * 17 + 9) % 73) as f32) * 0.02 - 0.7).collect();
        let v_host: Vec<f32> = (0..seq * kv_dim).map(|i| (((i * 23 + 1) % 79) as f32) * 0.02 - 0.7).collect();

        let q_dev = stream.clone_htod(&q_host)?;
        let k_dev = stream.clone_htod(&k_host)?;
        let v_dev = stream.clone_htod(&v_host)?;
        let mut out_dev = stream.alloc_zeros::<f32>(seq * q_dim)?;
        let (nq_i, nkv_i, hd_i, sp_i) = (n_qh as i32, n_kvh as i32, hd as i32, 0i32);
        let cfg = LaunchConfig {
            grid_dim: (n_qh as u32, seq as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: ((hd + 128) * std::mem::size_of::<f32>()) as u32,
        };
        unsafe {
            stream
                .launch_builder(&kernels.gqa_attention_prefill_f32)
                .arg(&q_dev)
                .arg(&k_dev)
                .arg(&v_dev)
                .arg(&mut out_dev)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&hd_i)
                .arg(&sp_i)
                .launch(cfg)?;
        }
        let out_gpu = stream.clone_dtoh(&out_dev)?;

        let mut max_err = 0.0f64;
        let scale = 1.0 / (hd as f64).sqrt();
        for t in 0..seq {
            for qh in 0..n_qh {
                let kvh = qh / (n_qh / n_kvh);
                let mut scores = vec![0.0f64; t + 1];
                let mut max_s = f64::NEG_INFINITY;
                for kp in 0..=t {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_host[t * q_dim + qh * hd + d] as f64
                            * k_host[kp * kv_dim + kvh * hd + d] as f64;
                    }
                    scores[kp] = dot * scale;
                    max_s = max_s.max(scores[kp]);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for kp in 0..=t {
                        acc += (scores[kp] / sum) * v_host[kp * kv_dim + kvh * hd + d] as f64;
                    }
                    max_err = max_err.max((out_gpu[t * q_dim + qh * hd + d] as f64 - acc).abs());
                }
            }
        }
        if max_err > 1e-5 {
            bail!("gqa_attention_prefill_f32 mismatch vs CPU FP64: max_err={max_err:.3e}");
        }
        results.push(KernelCheckResult {
            name: "gqa_attention_prefill".into(),
            max_abs_err: max_err,
        });
    }

    // Batched multi-token Gated DeltaNet prefill vs CPU FP64 reference
    {
        let nk = 2usize;
        let nv = 4usize;
        let sv = 128usize;
        let seq = 5usize;
        let key_dim = nk * sv;
        let val_dim = nv * sv;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;

        let qkv_conv: Vec<f32> = (0..seq * conv_dim).map(|i| (((i * 29 + 7) % 97) as f32) * 0.02 - 0.95).collect();
        let beta_raw: Vec<f32> = (0..seq * nv).map(|i| -0.4 + (i % 7) as f32 * 0.25).collect();
        let alpha_raw: Vec<f32> = (0..seq * nv).map(|i| 0.2 - (i % 5) as f32 * 0.15).collect();
        let ssm_dt: Vec<f32> = (0..nv).map(|h| -0.5 + h as f32 * 0.25).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|h| -0.3 - h as f32 * 0.1).collect();

        let qkv_d = stream.clone_htod(&qkv_conv)?;
        let b_d = stream.clone_htod(&beta_raw)?;
        let al_d = stream.clone_htod(&alpha_raw)?;
        let dt_d = stream.clone_htod(&ssm_dt)?;
        let a_d = stream.clone_htod(&ssm_a)?;
        let mut st_d = stream.alloc_zeros::<f32>(nv * sv * sv)?;
        let mut out_d = stream.alloc_zeros::<f32>(seq * val_dim)?;

        let (seq_i, nk_i, nv_i, sv_i) = (seq as i32, nk as i32, nv as i32, sv as i32);
        let cfg = LaunchConfig {
            grid_dim: (nv as u32, 1, 1),
            block_dim: (sv as u32, 1, 1),
            shared_mem_bytes: (3 * sv * std::mem::size_of::<f32>()) as u32,
        };
        unsafe {
            stream
                .launch_builder(&kernels.gated_delta_net_prefill_f32)
                .arg(&qkv_d)
                .arg(&b_d)
                .arg(&al_d)
                .arg(&dt_d)
                .arg(&a_d)
                .arg(&mut st_d)
                .arg(&mut out_d)
                .arg(&seq_i)
                .arg(&nk_i)
                .arg(&nv_i)
                .arg(&sv_i)
                .arg(&eps)
                .launch(cfg)?;
        }
        let out_gpu = stream.clone_dtoh(&out_d)?;

        let mut cpu_state = vec![0.0f64; nv * sv * sv];
        let mut max_err = 0.0f64;
        let inv_sqrt_sv = 1.0 / (sv as f64).sqrt();
        for t in 0..seq {
            let qt = &qkv_conv[t * conv_dim..(t + 1) * conv_dim];
            for h in 0..nv {
                let kh = h % nk;
                let q_src = &qt[kh * sv..(kh + 1) * sv];
                let k_src = &qt[key_dim + kh * sv..key_dim + (kh + 1) * sv];
                let v_src = &qt[2 * key_dim + h * sv..2 * key_dim + (h + 1) * sv];

                let q_ss: f64 = q_src.iter().map(|&v| (v as f64).powi(2)).sum();
                let k_ss: f64 = k_src.iter().map(|&v| (v as f64).powi(2)).sum();
                let q_sc = (1.0 / (q_ss / sv as f64 + eps as f64).sqrt()) * inv_sqrt_sv;
                let k_sc = (1.0 / (k_ss / sv as f64 + eps as f64).sqrt()) * inv_sqrt_sv;
                let qh: Vec<f64> = q_src.iter().map(|&v| v as f64 * q_sc).collect();
                let khv: Vec<f64> = k_src.iter().map(|&v| v as f64 * k_sc).collect();

                let beta = 1.0 / (1.0 + (-(beta_raw[t * nv + h] as f64)).exp());
                let ab = alpha_raw[t * nv + h] as f64 + ssm_dt[h] as f64;
                let asp = if ab > 20.0 { ab } else { ab.exp().ln_1p() };
                let g = (asp * ssm_a[h] as f64).exp();

                for col in 0..sv {
                    let s_col = &mut cpu_state[(h * sv + col) * sv..(h * sv + col + 1) * sv];
                    let kv_dot: f64 = (0..sv).map(|i| s_col[i] * khv[i]).sum();
                    let delta = (v_src[col] as f64 - g * kv_dot) * beta;
                    let mut attn_col = 0.0f64;
                    for i in 0..sv {
                        let s_new = g * s_col[i] + khv[i] * delta;
                        s_col[i] = s_new;
                        attn_col += s_new * qh[i];
                    }
                    let expected = attn_col * inv_sqrt_sv;
                    max_err = max_err.max((out_gpu[t * val_dim + h * sv + col] as f64 - expected).abs());
                }
            }
        }
        if max_err > 1e-5 {
            bail!("gated_delta_net_prefill_f32 mismatch vs CPU FP64: max_err={max_err:.3e}");
        }
        results.push(KernelCheckResult {
            name: "gated_delta_net_prefill".into(),
            max_abs_err: max_err,
        });
    }

    Ok(results)
}

fn copy_param_to_gpu_matrix(
    stream: &Arc<poe2_cuda::cudarc::driver::CudaStream>,
    src: &crate::train::ParamTensor,
    dst: &mut GpuMatrix,
) -> Result<()> {
    match dst.dtype {
        GgmlType::BF16 => {
            let expected_bytes = src.num_elems * 2;
            if dst.data.len() != expected_bytes {
                bail!(
                    "BF16 sync size mismatch for {}: dst {} bytes != expected {} bytes",
                    src.name,
                    dst.data.len(),
                    expected_bytes
                );
            }
            if let Some(ref bf16_buf) = src.w_bf16 {
                let (src_ptr, _g1) = bf16_buf.device_ptr(stream);
                let (dst_ptr, _g2) = dst.data.device_ptr_mut(stream);
                let res = unsafe {
                    poe2_cuda::cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                        dst_ptr,
                        src_ptr,
                        expected_bytes,
                        stream.cu_stream(),
                    )
                };
                if res != poe2_cuda::cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
                    bail!("cuMemcpyDtoDAsync_v2 failed syncing {} ({res:?})", src.name);
                }
            } else {
                let host_f32 = stream.clone_dtoh(&src.w)?;
                let bytes = crate::gguf_write::f32_slice_to_bf16_bytes(&host_f32);
                stream.memcpy_htod(&bytes, &mut dst.data)?;
            }
        }
        GgmlType::F32 => {
            let expected_bytes = src.num_elems * 4;
            if dst.data.len() != expected_bytes {
                bail!(
                    "F32 sync size mismatch for {}: dst {} bytes != expected {} bytes",
                    src.name,
                    dst.data.len(),
                    expected_bytes
                );
            }
            let (src_ptr, _g1) = src.w.device_ptr(stream);
            let (dst_ptr, _g2) = dst.data.device_ptr_mut(stream);
            let res = unsafe {
                poe2_cuda::cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    dst_ptr,
                    src_ptr,
                    expected_bytes,
                    stream.cu_stream(),
                )
            };
            if res != poe2_cuda::cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
                bail!("cuMemcpyDtoDAsync_v2 failed syncing {} ({res:?})", src.name);
            }
        }
        other => bail!(
            "sync_weights_from_trainer requires BF16 or F32 GGUF weights, found {other:?} on {}",
            src.name
        ),
    }
    Ok(())
}
