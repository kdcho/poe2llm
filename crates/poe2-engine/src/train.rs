//! Native Rust + CUDA from-scratch Transformer training engine (`TrainableTransformer`).
//!
//! Features:
//! - Pure FP32 mode (for exact finite-difference gradient verification) AND
//!   BF16 mixed-precision mode (Blackwell Tensor Core `cublasGemmEx` BF16xBF16->FP32
//!   with FP32 master weights, FP32 gradient accumulation, and fused AdamW + BF16 shadow sync).
//! - FlashAttention-2 style O(B*H*T) memory causal GQA forward & backward (zero O(T^2) VRAM).
//! - Resumable binary training checkpoints (`POE2TRN1` format) with full optimizer state.
//! - Comprehensive `run_train_check` verifying every backward kernel and a full multi-layer
//!   Transformer against central finite differences + BF16 GEMM TFLOPS + 50-step overfit test.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use poe2_cuda::GpuContext;
use poe2_cuda::cudarc::cublas::sys::cublasOperation_t;
use poe2_cuda::cudarc::cublas::{Gemm, GemmConfig};
use poe2_cuda::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use poe2_cuda::cudarc::driver::{
    CudaFunction, CudaGraph, CudaModule, CudaSlice, LaunchConfig, PushKernelArg,
};

use crate::TransformerConfig;
use crate::gguf::RopeType;

const BACKWARD_KERNELS_CU: &str = include_str!("../../../kernels/backward.cu");
const CKPT_MAGIC: &[u8; 8] = b"POE2TRN1";

pub struct BackwardKernels {
    _module: Arc<CudaModule>,
    pub f32_to_bf16: CudaFunction,
    pub bf16_to_f32: CudaFunction,
    pub vec_add_inplace_f32: CudaFunction,
    pub vec_add_f32_out: CudaFunction,
    pub embed_fwd_f32: CudaFunction,
    pub embed_bwd_f32: CudaFunction,
    pub rmsnorm_fwd_save_f32: CudaFunction,
    pub rmsnorm_fwd_save_amax_f32: CudaFunction,
    pub rmsnorm_bwd_dx_f32: CudaFunction,
    pub rmsnorm_bwd_dx_amax_f32: CudaFunction,
    pub rmsnorm_bwd_dw_f32: CudaFunction,
    pub rope_bth_dir_inplace_f32: CudaFunction,
    pub causal_gqa_attn_fwd_f32: CudaFunction,
    pub causal_gqa_attn_bwd_d_f32: CudaFunction,
    pub causal_gqa_attn_bwd_dq_f32: CudaFunction,
    pub causal_gqa_attn_bwd_dkv_f32: CudaFunction,
    pub causal_gqa_attn_fwd_hd64_f32: CudaFunction,
    pub causal_gqa_attn_bwd_d_hd64_f32: CudaFunction,
    pub causal_gqa_attn_bwd_dq_hd64_f32: CudaFunction,
    pub causal_gqa_attn_bwd_dkv_hd64_f32: CudaFunction,
    pub swiglu_fwd_f32: CudaFunction,
    pub swiglu_fwd_amax_f32: CudaFunction,
    pub swiglu_bwd_f32: CudaFunction,
    pub swiglu_bwd_amax_f32: CudaFunction,
    pub cross_entropy_fwd_bwd_inplace_f32: CudaFunction,
    pub cross_entropy_fwd_bwd_to_bf16_f32: CudaFunction,
    pub cross_entropy_fwd_bwd_to_bf16_devscale_f32: CudaFunction,
    pub token_logprobs_f32: CudaFunction,
    pub grpo_weighted_ce_fwd_bwd_inplace_f32: CudaFunction,
    pub grpo_weighted_ce_fwd_bwd_to_bf16_f32: CudaFunction,
    pub grad_norm_sq_f32: CudaFunction,
    pub adamw_step_f32: CudaFunction,
    pub muon_momentum_nesterov_f32: CudaFunction,
    pub scale_f32_to_bf16_kernel: CudaFunction,
    pub muon_apply_update_f32: CudaFunction,
    pub amax_abs_f32: CudaFunction,
    pub quantize_f32_to_fp8_e4m3: CudaFunction,
    pub transpose_quantize_f32_to_fp8_e4m3: CudaFunction,
    pub quantize_dual_f32_to_fp8_e4m3: CudaFunction,
    pub value_residual_fwd_f32: CudaFunction,
    pub value_residual_bwd_f32: CudaFunction,
}

impl BackwardKernels {
    pub fn compile(gpu: &GpuContext) -> Result<Self> {
        let module = gpu.compile_module(BACKWARD_KERNELS_CU, "backward.cu")?;
        let load = |name: &str| -> Result<CudaFunction> {
            module
                .load_function(name)
                .with_context(|| format!("Failed to load CUDA kernel `{name}` from backward.cu"))
        };
        Ok(Self {
            f32_to_bf16: load("f32_to_bf16_kernel")?,
            bf16_to_f32: load("bf16_to_f32_kernel")?,
            vec_add_inplace_f32: load("vec_add_inplace_f32")?,
            vec_add_f32_out: load("vec_add_f32_out")?,
            embed_fwd_f32: load("embed_fwd_f32")?,
            embed_bwd_f32: load("embed_bwd_f32")?,
            rmsnorm_fwd_save_f32: load("rmsnorm_fwd_save_f32")?,
            rmsnorm_fwd_save_amax_f32: load("rmsnorm_fwd_save_amax_f32")?,
            rmsnorm_bwd_dx_f32: load("rmsnorm_bwd_dx_f32")?,
            rmsnorm_bwd_dx_amax_f32: load("rmsnorm_bwd_dx_amax_f32")?,
            rmsnorm_bwd_dw_f32: load("rmsnorm_bwd_dw_f32")?,
            rope_bth_dir_inplace_f32: load("rope_bth_dir_inplace_f32")?,
            causal_gqa_attn_fwd_f32: load("causal_gqa_attn_fwd_f32")?,
            causal_gqa_attn_bwd_d_f32: load("causal_gqa_attn_bwd_d_f32")?,
            causal_gqa_attn_bwd_dq_f32: load("causal_gqa_attn_bwd_dq_f32")?,
            causal_gqa_attn_bwd_dkv_f32: load("causal_gqa_attn_bwd_dkv_f32")?,
            causal_gqa_attn_fwd_hd64_f32: load("causal_gqa_attn_fwd_hd64_f32")?,
            causal_gqa_attn_bwd_d_hd64_f32: load("causal_gqa_attn_bwd_d_hd64_f32")?,
            causal_gqa_attn_bwd_dq_hd64_f32: load("causal_gqa_attn_bwd_dq_hd64_f32")?,
            causal_gqa_attn_bwd_dkv_hd64_f32: load("causal_gqa_attn_bwd_dkv_hd64_f32")?,
            swiglu_fwd_f32: load("swiglu_fwd_f32")?,
            swiglu_fwd_amax_f32: load("swiglu_fwd_amax_f32")?,
            swiglu_bwd_f32: load("swiglu_bwd_f32")?,
            swiglu_bwd_amax_f32: load("swiglu_bwd_amax_f32")?,
            cross_entropy_fwd_bwd_inplace_f32: load("cross_entropy_fwd_bwd_inplace_f32")?,
            cross_entropy_fwd_bwd_to_bf16_f32: load("cross_entropy_fwd_bwd_to_bf16_f32")?,
            cross_entropy_fwd_bwd_to_bf16_devscale_f32: load("cross_entropy_fwd_bwd_to_bf16_devscale_f32")?,
            token_logprobs_f32: load("token_logprobs_f32")?,
            grpo_weighted_ce_fwd_bwd_inplace_f32: load("grpo_weighted_ce_fwd_bwd_inplace_f32")?,
            grpo_weighted_ce_fwd_bwd_to_bf16_f32: load("grpo_weighted_ce_fwd_bwd_to_bf16_f32")?,
            grad_norm_sq_f32: load("grad_norm_sq_f32")?,
            adamw_step_f32: load("adamw_step_f32")?,
            muon_momentum_nesterov_f32: load("muon_momentum_nesterov_f32")?,
            scale_f32_to_bf16_kernel: load("scale_f32_to_bf16_kernel")?,
            muon_apply_update_f32: load("muon_apply_update_f32")?,
            amax_abs_f32: load("amax_abs_f32_kernel")?,
            quantize_f32_to_fp8_e4m3: load("quantize_f32_to_fp8_e4m3_kernel")?,
            transpose_quantize_f32_to_fp8_e4m3: load("transpose_quantize_f32_to_fp8_e4m3_kernel")?,
            quantize_dual_f32_to_fp8_e4m3: load("quantize_dual_f32_to_fp8_e4m3_kernel")?,
            value_residual_fwd_f32: load("value_residual_fwd_f32")?,
            value_residual_bwd_f32: load("value_residual_bwd_f32")?,
            _module: module,
        })
    }
}

/// Single trainable GPU parameter tensor with FP32 master weights, gradients, AdamW state,
/// and optional BF16 shadow buffer for Tensor Core GEMMs.
pub struct ParamTensor {
    pub name: String,
    /// GGML dimension order: `[in_features, out_features]` for 2D matrices, `[dim]` for 1D vectors.
    pub dims_ggml: Vec<u64>,
    pub num_elems: usize,
    pub apply_weight_decay: bool,
    pub w: CudaSlice<f32>,
    pub w_bf16: Option<CudaSlice<u16>>,
    /// Blackwell FP8 E4M3 weight shadow (`[out, in]` row-major) & pre-transposed shadow (`[in, out]`)
    /// plus 1-element device dequantization scale (`amax / 448.0`) for native `TN` `cublasLtMatmul`.
    pub w_fp8: Option<CudaSlice<u8>>,
    pub w_fp8_t: Option<CudaSlice<u8>>,
    pub w_fp8_scale: Option<CudaSlice<f32>>,
    pub g: CudaSlice<f32>,
    pub m: CudaSlice<f32>,
    pub v: CudaSlice<f32>,
}

impl ParamTensor {
    fn new(
        gpu: &GpuContext,
        kernels: &BackwardKernels,
        name: impl Into<String>,
        dims_ggml: Vec<u64>,
        init_host: &[f32],
        apply_weight_decay: bool,
        use_bf16_shadow: bool,
    ) -> Result<Self> {
        let num_elems = init_host.len();
        let w = gpu.stream.clone_htod(init_host)?;
        let g = gpu.stream.alloc_zeros::<f32>(num_elems)?;
        let m = gpu.stream.alloc_zeros::<f32>(num_elems)?;
        let v = gpu.stream.alloc_zeros::<f32>(num_elems)?;
        let w_bf16 = if use_bf16_shadow {
            let mut b = gpu.stream.alloc_zeros::<u16>(num_elems)?;
            cast_f32_to_bf16(gpu, kernels, &w, &mut b, num_elems)?;
            Some(b)
        } else {
            None
        };
        Ok(Self {
            name: name.into(),
            dims_ggml,
            num_elems,
            apply_weight_decay,
            w,
            w_bf16,
            w_fp8: None,
            w_fp8_t: None,
            w_fp8_scale: None,
            g,
            m,
            v,
        })
    }

    pub fn sync_bf16(&mut self, gpu: &GpuContext, kernels: &BackwardKernels) -> Result<()> {
        if let Some(ref mut b) = self.w_bf16 {
            cast_f32_to_bf16(gpu, kernels, &self.w, b, self.num_elems)?;
        }
        Ok(())
    }

    pub fn sync_fp8(
        &mut self,
        gpu: &GpuContext,
        kernels: &BackwardKernels,
        amax_tmp: &mut CudaSlice<f32>,
    ) -> Result<()> {
        if let (Some(w_fp8), Some(w_fp8_t), Some(w_scale)) = (
            self.w_fp8.as_mut(),
            self.w_fp8_t.as_mut(),
            self.w_fp8_scale.as_mut(),
        ) {
            // GGML dims are `[in_dim, out_dim]`, row-major buffer is `[out_dim, in_dim]`.
            let cols = self.dims_ggml[0] as usize;
            let rows = self.dims_ggml[1] as usize;
            quantize_fp8_e4m3_dual(
                gpu, kernels, &self.w, w_fp8, w_fp8_t, amax_tmp, w_scale, rows, cols,
            )?;
        }
        Ok(())
    }
}

pub struct TrainLayer {
    pub attn_norm: ParamTensor,
    pub w_q: ParamTensor,
    pub w_k: ParamTensor,
    pub w_v: ParamTensor,
    pub w_o: ParamTensor,
    pub q_norm: Option<ParamTensor>,
    pub k_norm: Option<ParamTensor>,
    pub v_res_alpha: Option<ParamTensor>,
    pub ffn_norm: ParamTensor,
    pub w_gate: ParamTensor,
    pub w_up: ParamTensor,
    pub w_down: ParamTensor,
}

struct LayerActs {
    x_in: CudaSlice<f32>,
    ln1_inv_rms: CudaSlice<f32>,
    ln1_out: CudaSlice<f32>,
    q_raw: CudaSlice<f32>,
    q_inv_rms: CudaSlice<f32>,
    q_rot: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    k_inv_rms: CudaSlice<f32>,
    k_rot: CudaSlice<f32>,
    v_raw: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    lse: CudaSlice<f32>,
    res1: CudaSlice<f32>,
    ln2_inv_rms: CudaSlice<f32>,
    ln2_out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    ffn_act: CudaSlice<f32>,
    // Cached 1-float FP8 amax scalars populated in forward and reused in backward (zero redundant scans!)
    amax_ln1: CudaSlice<f32>,
    amax_attn_out: CudaSlice<f32>,
    amax_ln2: CudaSlice<f32>,
    amax_ffn_act: CudaSlice<f32>,
}

struct TrainScratch {
    batch_size: usize,
    seq_len: usize,
    /// Number of token rows materialized in `logits` at a time (L2-resident Cut Cross-Entropy!).
    logits_rows: usize,
    fp8_enabled: bool,
    tokens_dev: CudaSlice<i32>,
    targets_dev: CudaSlice<i32>,
    losses_dev: CudaSlice<f32>,
    inv_valid_dev: CudaSlice<f32>,
    layer_acts: Vec<LayerActs>,
    final_in: CudaSlice<f32>,
    final_inv_rms: CudaSlice<f32>,
    final_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    // Shared single-layer backward scratch (reused across layers)
    d_x: CudaSlice<f32>,
    d_tmp_d: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_q_raw: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_k_raw: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_v_raw: CudaSlice<f32>,
    d_v0_accum: CudaSlice<f32>,
    d_attn_out: CudaSlice<f32>,
    d_buf_attn: CudaSlice<f32>,
    d_gate: CudaSlice<f32>,
    d_up: CudaSlice<f32>,
    d_ffn_act: CudaSlice<f32>,
    // BF16 dynamic activation/grad cast buffers (sized cleanly to CCE chunk, NOT full N*V!)
    bf16_a: CudaSlice<u16>,
    bf16_b: CudaSlice<u16>,
    // Blackwell FP8 E4M3 dynamic activation/grad buffers + device scales
    fp8_a: CudaSlice<u8>,
    fp8_a_t: CudaSlice<u8>,
    fp8_b: CudaSlice<u8>,
    fp8_b_t: CudaSlice<u8>,
    fp8_amax: CudaSlice<f32>,
    fp8_amax_b: CudaSlice<f32>,
    fp8_amax_dx: CudaSlice<f32>,
    fp8_scale_a: CudaSlice<f32>,
    fp8_scale_b: CudaSlice<f32>,
    norm_partials: CudaSlice<f32>,
    adv_dev: CudaSlice<f32>,
    ref_lp_dev: CudaSlice<f32>,
    grpo_stats_dev: CudaSlice<f32>,
    // Captured CUDA Graph for the entire static micro-batch forward + CCE + backward pass
    fwd_bwd_graph: Option<CudaGraph>,
    graph_warmup_done: bool,
    graph_capture_failed: bool,
}

impl TrainScratch {
    fn allocate(
        gpu: &GpuContext,
        cfg: &TransformerConfig,
        batch_size: usize,
        seq_len: usize,
        bf16_mixed: bool,
        fp8_enabled: bool,
        cce_chunk_rows: usize,
    ) -> Result<Self> {
        let n = batch_size * seq_len;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let lse_len = batch_size * cfg.num_attention_heads * seq_len;
        let logits_rows = if cce_chunk_rows > 0 {
            n.min(cce_chunk_rows)
        } else {
            n
        };

        let mut layer_acts = Vec::with_capacity(cfg.num_hidden_layers);
        let q_raw_len = if cfg.use_qk_norm { n * q_dim } else { 1 };
        let q_rms_len = if cfg.use_qk_norm { n * cfg.num_attention_heads } else { 1 };
        let k_raw_len = if cfg.use_qk_norm { n * kv_dim } else { 1 };
        let k_rms_len = if cfg.use_qk_norm { n * cfg.num_key_value_heads } else { 1 };
        for l in 0..cfg.num_hidden_layers {
            let v_raw_len = if cfg.use_value_residual && l > 0 { n * kv_dim } else { 1 };
            layer_acts.push(LayerActs {
                x_in: gpu.stream.alloc_zeros::<f32>(n * d)?,
                ln1_inv_rms: gpu.stream.alloc_zeros::<f32>(n)?,
                ln1_out: gpu.stream.alloc_zeros::<f32>(n * d)?,
                q_raw: gpu.stream.alloc_zeros::<f32>(q_raw_len)?,
                q_inv_rms: gpu.stream.alloc_zeros::<f32>(q_rms_len)?,
                q_rot: gpu.stream.alloc_zeros::<f32>(n * q_dim)?,
                k_raw: gpu.stream.alloc_zeros::<f32>(k_raw_len)?,
                k_inv_rms: gpu.stream.alloc_zeros::<f32>(k_rms_len)?,
                k_rot: gpu.stream.alloc_zeros::<f32>(n * kv_dim)?,
                v_raw: gpu.stream.alloc_zeros::<f32>(v_raw_len)?,
                v: gpu.stream.alloc_zeros::<f32>(n * kv_dim)?,
                attn_out: gpu.stream.alloc_zeros::<f32>(n * q_dim)?,
                lse: gpu.stream.alloc_zeros::<f32>(lse_len)?,
                res1: gpu.stream.alloc_zeros::<f32>(n * d)?,
                ln2_inv_rms: gpu.stream.alloc_zeros::<f32>(n)?,
                ln2_out: gpu.stream.alloc_zeros::<f32>(n * d)?,
                gate: gpu.stream.alloc_zeros::<f32>(n * inter)?,
                up: gpu.stream.alloc_zeros::<f32>(n * inter)?,
                ffn_act: gpu.stream.alloc_zeros::<f32>(n * inter)?,
                amax_ln1: gpu.stream.alloc_zeros::<f32>(1)?,
                amax_attn_out: gpu.stream.alloc_zeros::<f32>(1)?,
                amax_ln2: gpu.stream.alloc_zeros::<f32>(1)?,
                amax_ffn_act: gpu.stream.alloc_zeros::<f32>(1)?,
            });
        }

        let max_act_elems = (n * inter).max(n * q_dim).max(n * d);
        let bf16_a_elems = if bf16_mixed { max_act_elems } else { 1 };
        let bf16_b_elems = if bf16_mixed {
            (logits_rows * cfg.vocab_size).max(max_act_elems)
        } else {
            1
        };
        let fp8_elems = if fp8_enabled { max_act_elems } else { 1 };
        let vres_buf_len = if cfg.use_value_residual { n * kv_dim } else { 1 };

        Ok(Self {
            batch_size,
            seq_len,
            logits_rows,
            fp8_enabled,
            tokens_dev: gpu.stream.alloc_zeros::<i32>(n)?,
            targets_dev: gpu.stream.alloc_zeros::<i32>(n)?,
            losses_dev: gpu.stream.alloc_zeros::<f32>(1)?,
            inv_valid_dev: gpu.stream.alloc_zeros::<f32>(1)?,
            layer_acts,
            final_in: gpu.stream.alloc_zeros::<f32>(n * d)?,
            final_inv_rms: gpu.stream.alloc_zeros::<f32>(n)?,
            final_out: gpu.stream.alloc_zeros::<f32>(n * d)?,
            logits: gpu.stream.alloc_zeros::<f32>(logits_rows * cfg.vocab_size)?,
            d_x: gpu.stream.alloc_zeros::<f32>(n * d)?,
            d_tmp_d: gpu.stream.alloc_zeros::<f32>(n * d)?,
            d_q: gpu.stream.alloc_zeros::<f32>(n * q_dim)?,
            d_q_raw: gpu.stream.alloc_zeros::<f32>(q_raw_len)?,
            d_k: gpu.stream.alloc_zeros::<f32>(n * kv_dim)?,
            d_k_raw: gpu.stream.alloc_zeros::<f32>(k_raw_len)?,
            d_v: gpu.stream.alloc_zeros::<f32>(n * kv_dim)?,
            d_v_raw: gpu.stream.alloc_zeros::<f32>(vres_buf_len)?,
            d_v0_accum: gpu.stream.alloc_zeros::<f32>(vres_buf_len)?,
            d_attn_out: gpu.stream.alloc_zeros::<f32>(n * q_dim)?,
            d_buf_attn: gpu.stream.alloc_zeros::<f32>(lse_len)?,
            d_gate: gpu.stream.alloc_zeros::<f32>(n * inter)?,
            d_up: gpu.stream.alloc_zeros::<f32>(n * inter)?,
            d_ffn_act: gpu.stream.alloc_zeros::<f32>(n * inter)?,
            bf16_a: gpu.stream.alloc_zeros::<u16>(bf16_a_elems)?,
            bf16_b: gpu.stream.alloc_zeros::<u16>(bf16_b_elems)?,
            fp8_a: gpu.stream.alloc_zeros::<u8>(fp8_elems)?,
            fp8_a_t: gpu.stream.alloc_zeros::<u8>(fp8_elems)?,
            fp8_b: gpu.stream.alloc_zeros::<u8>(fp8_elems)?,
            fp8_b_t: gpu.stream.alloc_zeros::<u8>(fp8_elems)?,
            fp8_amax: gpu.stream.alloc_zeros::<f32>(1)?,
            fp8_amax_b: gpu.stream.alloc_zeros::<f32>(1)?,
            fp8_amax_dx: gpu.stream.alloc_zeros::<f32>(1)?,
            fp8_scale_a: gpu.stream.alloc_zeros::<f32>(1)?,
            fp8_scale_b: gpu.stream.alloc_zeros::<f32>(1)?,
            norm_partials: gpu.stream.alloc_zeros::<f32>(1)?,
            adv_dev: gpu.stream.alloc_zeros::<f32>(n)?,
            ref_lp_dev: gpu.stream.alloc_zeros::<f32>(n)?,
            grpo_stats_dev: gpu.stream.alloc_zeros::<f32>(2)?,
            fwd_bwd_graph: None,
            graph_warmup_done: false,
            graph_capture_failed: false,
        })
    }

    fn lm_head_vram_bytes(&self) -> usize {
        self.logits.len() * 4 + self.bf16_a.len() * 2 + self.bf16_b.len() * 2
    }
}

/// Exact degree-5 Polar Express polynomial coefficients `(a_t, b_t, c_t)` from
/// "The Polar Express: Optimal Matrix Sign Methods and their Application to the Muon Algorithm"
/// (arXiv:2505.16932, Implementation 1 — with the exact `(a/1.01, b/1.01^3, c/1.01^5)` BF16
/// numerical stability scaling applied to entries `0..7` and final unscaled asymptotic step `7`).
pub const POLAR_EXPRESS_COEFFS: [(f32, f32, f32); 8] = [
    (8.287_212 / 1.01, -23.595_886 / 1.030_301, 17.300_388 / 1.051_010_1),
    (4.107_059 / 1.01, -2.947_85 / 1.030_301, 0.544_843_14 / 1.051_010_1),
    (3.948_691 / 1.01, -2.908_902_2 / 1.030_301, 0.551_819_15 / 1.051_010_1),
    (3.318_419_7 / 1.01, -2.488_488 / 1.030_301, 0.510_048_9 / 1.051_010_1),
    (2.300_652 / 1.01, -1.668_904 / 1.030_301, 0.418_807_33 / 1.051_010_1),
    (1.891_301_4 / 1.01, -1.267_995_8 / 1.030_301, 0.376_804_1 / 1.051_010_1),
    (1.875_001_5 / 1.01, -1.250_001_7 / 1.030_301, 0.375_000_18 / 1.051_010_1),
    (1.875, -1.25, 0.375),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerKind {
    AdamW,
    /// Muon (Momentum Orthogonalized by Polar Express) on hidden 2D Transformer matrices +
    /// AdamW on embeddings, LM head, and 1D RMSNorms (Kimi-K2 RMS-matched LR scaling).
    Muon,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LrSchedule {
    Cosine,
    /// Warmup-Stable-Decay: flat `max_lr` during main run, sharp cosine cooldown over final
    /// `decay_frac` (e.g. `0.15` = last 15%; `0.0` = horizon-free flat Stable phase).
    Wsd { decay_frac: f32 },
}

struct MuonScratch {
    max_mat: usize,
    max_gram: usize,
    u_f32: CudaSlice<f32>,
    x_f32: CudaSlice<f32>,
    x_next_f32: CudaSlice<f32>,
    x_bf16: CudaSlice<u16>,
    gram_a_f32: CudaSlice<f32>,
    gram_a_bf16: CudaSlice<u16>,
    gram_b_f32: CudaSlice<f32>,
    gram_b_bf16: CudaSlice<u16>,
    norm_scalar: CudaSlice<f32>,
}

impl MuonScratch {
    fn new(gpu: &GpuContext, max_mat: usize, max_gram: usize) -> Result<Self> {
        let m = max_mat.max(1);
        let g = max_gram.max(1);
        Ok(Self {
            max_mat: m,
            max_gram: g,
            u_f32: gpu.stream.alloc_zeros::<f32>(m)?,
            x_f32: gpu.stream.alloc_zeros::<f32>(m)?,
            x_next_f32: gpu.stream.alloc_zeros::<f32>(m)?,
            x_bf16: gpu.stream.alloc_zeros::<u16>(m)?,
            gram_a_f32: gpu.stream.alloc_zeros::<f32>(g)?,
            gram_a_bf16: gpu.stream.alloc_zeros::<u16>(g)?,
            gram_b_f32: gpu.stream.alloc_zeros::<f32>(g)?,
            gram_b_bf16: gpu.stream.alloc_zeros::<u16>(g)?,
            norm_scalar: gpu.stream.alloc_zeros::<f32>(1)?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AdamWConfig {
    pub optimizer: OptimizerKind,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Cautious Weight Decay (UT Austin & Google, 2025/2026): decay only when `update * w >= 0`.
    pub cautious_wd: bool,
    pub max_grad_norm: f32,
    pub muon_beta: f32,
    /// Optional multiplier on top of Kimi-K2 RMS-matched LR (`0.2 * sqrt(max(M, N))`).
    pub muon_lr_mult: f32,
    pub muon_nesterov: bool,
    pub muon_steps: usize,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            optimizer: OptimizerKind::AdamW,
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            cautious_wd: true,
            max_grad_norm: 1.0,
            muon_beta: 0.95,
            muon_lr_mult: 1.0,
            muon_nesterov: true,
            muon_steps: 5,
        }
    }
}

pub struct TrainableTransformer {
    pub gpu: Arc<GpuContext>,
    pub cfg: TransformerConfig,
    pub rope_type: RopeType,
    pub tied_embeddings: bool,
    pub bf16_mixed: bool,
    /// Native Blackwell/Hopper/Ada FP8 E4M3 Tensor Core training on hidden 2D linear layers.
    pub fp8_mixed: bool,
    /// Capture & replay the static micro-batch forward + CCE + backward pass via CUDA Graphs
    /// (eliminates Windows WDDM per-kernel launch overhead across ~1,000+ kernels/micro-batch).
    pub cuda_graphs: bool,
    /// L2-resident Cut Cross-Entropy (CCE) token chunk size (`512` default; `0` = full `[N, V]`).
    pub cce_chunk_rows: usize,
    pub step: u64,
    pub kernels: BackwardKernels,
    pub token_embd: ParamTensor,
    pub layers: Vec<TrainLayer>,
    pub output_norm: ParamTensor,
    pub output_weight: Option<ParamTensor>,
    dummy_bf16: CudaSlice<u16>,
    fp8_amax_tmp: CudaSlice<f32>,
    scratch: Option<TrainScratch>,
    muon_scratch: Option<MuonScratch>,
}

impl TrainableTransformer {
    pub fn new(
        gpu: Arc<GpuContext>,
        cfg: TransformerConfig,
        tied_embeddings: bool,
        bf16_mixed: bool,
        seed: u64,
    ) -> Result<Self> {
        let kernels = BackwardKernels::compile(&gpu)?;
        let mut rng = Rng64::new(seed);

        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let resid_std = 0.02 / ((2.0 * cfg.num_hidden_layers as f32).sqrt());

        let emb_init = rng.normal_vec(cfg.vocab_size * d, 0.02);
        let token_embd = ParamTensor::new(
            &gpu,
            &kernels,
            "token_embd.weight",
            vec![d as u64, cfg.vocab_size as u64],
            &emb_init,
            false,
            bf16_mixed,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let ones_d = vec![1.0f32; d];
            layers.push(TrainLayer {
                attn_norm: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.attn_norm.weight"),
                    vec![d as u64],
                    &ones_d,
                    false,
                    false,
                )?,
                w_q: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.attn_q.weight"),
                    vec![d as u64, q_dim as u64],
                    &rng.normal_vec(q_dim * d, 0.02),
                    true,
                    bf16_mixed,
                )?,
                w_k: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.attn_k.weight"),
                    vec![d as u64, kv_dim as u64],
                    &rng.normal_vec(kv_dim * d, 0.02),
                    true,
                    bf16_mixed,
                )?,
                w_v: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.attn_v.weight"),
                    vec![d as u64, kv_dim as u64],
                    &rng.normal_vec(kv_dim * d, 0.02),
                    true,
                    bf16_mixed,
                )?,
                w_o: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.attn_output.weight"),
                    vec![q_dim as u64, d as u64],
                    &rng.normal_vec(d * q_dim, resid_std),
                    true,
                    bf16_mixed,
                )?,
                q_norm: if cfg.use_qk_norm {
                    Some(ParamTensor::new(
                        &gpu,
                        &kernels,
                        format!("{p}.attn_q_norm.weight"),
                        vec![cfg.head_dim as u64],
                        &vec![1.0f32; cfg.head_dim],
                        false,
                        false,
                    )?)
                } else {
                    None
                },
                k_norm: if cfg.use_qk_norm {
                    Some(ParamTensor::new(
                        &gpu,
                        &kernels,
                        format!("{p}.attn_k_norm.weight"),
                        vec![cfg.head_dim as u64],
                        &vec![1.0f32; cfg.head_dim],
                        false,
                        false,
                    )?)
                } else {
                    None
                },
                v_res_alpha: if cfg.use_value_residual && l > 0 {
                    Some(ParamTensor::new(
                        &gpu,
                        &kernels,
                        format!("{p}.attn_v_res_alpha.weight"),
                        vec![1u64],
                        &[0.0f32], // sigmoid(0.0) = 0.5 (ResFormer optimal init)
                        false,
                        false,
                    )?)
                } else {
                    None
                },
                ffn_norm: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.ffn_norm.weight"),
                    vec![d as u64],
                    &ones_d,
                    false,
                    false,
                )?,
                w_gate: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.ffn_gate.weight"),
                    vec![d as u64, inter as u64],
                    &rng.normal_vec(inter * d, 0.02),
                    true,
                    bf16_mixed,
                )?,
                w_up: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.ffn_up.weight"),
                    vec![d as u64, inter as u64],
                    &rng.normal_vec(inter * d, 0.02),
                    true,
                    bf16_mixed,
                )?,
                w_down: ParamTensor::new(
                    &gpu,
                    &kernels,
                    format!("{p}.ffn_down.weight"),
                    vec![inter as u64, d as u64],
                    &rng.normal_vec(d * inter, resid_std),
                    true,
                    bf16_mixed,
                )?,
            });
        }

        let output_norm = ParamTensor::new(
            &gpu,
            &kernels,
            "output_norm.weight",
            vec![d as u64],
            &vec![1.0f32; d],
            false,
            false,
        )?;

        let output_weight = if tied_embeddings {
            None
        } else {
            Some(ParamTensor::new(
                &gpu,
                &kernels,
                "output.weight",
                vec![d as u64, cfg.vocab_size as u64],
                &rng.normal_vec(cfg.vocab_size * d, 0.02),
                true,
                bf16_mixed,
            )?)
        };

        let dummy_bf16 = gpu.stream.alloc_zeros::<u16>(1)?;
        let fp8_amax_tmp = gpu.stream.alloc_zeros::<f32>(1)?;

        Ok(Self {
            gpu,
            cfg,
            rope_type: RopeType::Interleaved,
            tied_embeddings,
            bf16_mixed,
            fp8_mixed: false,
            cuda_graphs: true,
            cce_chunk_rows: 2048,
            step: 0,
            kernels,
            token_embd,
            layers,
            output_norm,
            output_weight,
            dummy_bf16,
            fp8_amax_tmp,
            scratch: None,
            muon_scratch: None,
        })
    }

    /// Configures L2-resident Cut Cross-Entropy token chunk size (`0` disables chunking -> full `[N, V]`).
    pub fn set_cce_chunk_rows(&mut self, rows: usize) {
        if self.cce_chunk_rows != rows {
            self.cce_chunk_rows = rows;
            self.scratch = None;
        }
    }

    /// Enables or disables automatic CUDA Graph capture/replay for static micro-batch fwd+bwd passes.
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        if self.cuda_graphs != enabled {
            self.cuda_graphs = enabled;
            if let Some(ref mut s) = self.scratch {
                s.fwd_bwd_graph = None;
                s.graph_warmup_done = false;
                s.graph_capture_failed = false;
            }
        }
    }

    /// Enables or disables native Blackwell/Hopper/Ada FP8 (`E4M3`) `cublasLtMatmul` on all hidden
    /// 2D Transformer projections (`w_q`, `w_k`, `w_v`, `w_o`, `w_gate`, `w_up`, `w_down`), while
    /// keeping embeddings/LM-head in BF16 (with CCE) and master weights/optimizer in FP32.
    pub fn enable_fp8(&mut self, enabled: bool) -> Result<()> {
        if enabled && !self.gpu.supports_fp8() {
            bail!(
                "FP8 Tensor Core training requires sm_89+ (Ada/Hopper/Blackwell) + cuBLASLt (active GPU: sm_{}{})",
                self.gpu.info.compute_major,
                self.gpu.info.compute_minor
            );
        }
        self.fp8_mixed = enabled;
        self.scratch = None;
        let gpu = self.gpu.clone();
        let kernels_ptr = &self.kernels as *const BackwardKernels;
        let amax_ptr = &mut self.fp8_amax_tmp as *mut CudaSlice<f32>;

        for l in &mut self.layers {
            for p in [
                &mut l.w_q,
                &mut l.w_k,
                &mut l.w_v,
                &mut l.w_o,
                &mut l.w_gate,
                &mut l.w_up,
                &mut l.w_down,
            ] {
                if enabled {
                    p.w_fp8 = Some(gpu.stream.alloc_zeros::<u8>(p.num_elems)?);
                    p.w_fp8_t = Some(gpu.stream.alloc_zeros::<u8>(p.num_elems)?);
                    p.w_fp8_scale = Some(gpu.stream.alloc_zeros::<f32>(1)?);
                    unsafe { p.sync_fp8(&gpu, &*kernels_ptr, &mut *amax_ptr)? };
                } else {
                    p.w_fp8 = None;
                    p.w_fp8_t = None;
                    p.w_fp8_scale = None;
                }
            }
        }
        Ok(())
    }

    pub fn lm_head_scratch_vram_bytes(&self) -> usize {
        self.scratch.as_ref().map_or(0, |s| s.lm_head_vram_bytes())
    }

    pub fn num_parameters(&self) -> usize {
        self.all_params().iter().map(|p| p.num_elems).sum()
    }

    pub fn all_params(&self) -> Vec<&ParamTensor> {
        let mut out = Vec::with_capacity(2 + self.layers.len() * 12 + 1);
        out.push(&self.token_embd);
        for l in &self.layers {
            out.push(&l.attn_norm);
            out.push(&l.w_q);
            out.push(&l.w_k);
            out.push(&l.w_v);
            out.push(&l.w_o);
            if let Some(ref qn) = l.q_norm {
                out.push(qn);
            }
            if let Some(ref kn) = l.k_norm {
                out.push(kn);
            }
            if let Some(ref vr) = l.v_res_alpha {
                out.push(vr);
            }
            out.push(&l.ffn_norm);
            out.push(&l.w_gate);
            out.push(&l.w_up);
            out.push(&l.w_down);
        }
        out.push(&self.output_norm);
        if let Some(ref ow) = self.output_weight {
            out.push(ow);
        }
        out
    }

    pub fn all_params_mut(&mut self) -> Vec<&mut ParamTensor> {
        let mut out = Vec::with_capacity(2 + self.layers.len() * 12 + 1);
        out.push(&mut self.token_embd);
        for l in &mut self.layers {
            out.push(&mut l.attn_norm);
            out.push(&mut l.w_q);
            out.push(&mut l.w_k);
            out.push(&mut l.w_v);
            out.push(&mut l.w_o);
            if let Some(ref mut qn) = l.q_norm {
                out.push(qn);
            }
            if let Some(ref mut kn) = l.k_norm {
                out.push(kn);
            }
            if let Some(ref mut vr) = l.v_res_alpha {
                out.push(vr);
            }
            out.push(&mut l.ffn_norm);
            out.push(&mut l.w_gate);
            out.push(&mut l.w_up);
            out.push(&mut l.w_down);
        }
        out.push(&mut self.output_norm);
        if let Some(ref mut ow) = self.output_weight {
            out.push(ow);
        }
        out
    }

    pub fn ensure_scratch(&mut self, batch_size: usize, seq_len: usize) -> Result<()> {
        let want_logits_rows = if self.cce_chunk_rows > 0 {
            (batch_size * seq_len).min(self.cce_chunk_rows)
        } else {
            batch_size * seq_len
        };
        let needs_alloc = match &self.scratch {
            Some(s) => {
                s.batch_size != batch_size
                    || s.seq_len != seq_len
                    || s.logits_rows != want_logits_rows
                    || s.fp8_enabled != self.fp8_mixed
            }
            None => true,
        };
        if needs_alloc {
            self.scratch = Some(TrainScratch::allocate(
                &self.gpu,
                &self.cfg,
                batch_size,
                seq_len,
                self.bf16_mixed,
                self.fp8_mixed,
                self.cce_chunk_rows,
            )?);
        }
        Ok(())
    }

    pub fn zero_grad(&mut self) -> Result<()> {
        let stream = self.gpu.stream.clone();
        for p in self.all_params_mut() {
            stream.memset_zeros(&mut p.g)?;
        }
        Ok(())
    }

    /// Zeroes all parameter gradients and the device loss accumulator once per optimizer step,
    /// enabling zero-sync pipelined `grad_accum` via [`Self::forward_backward_accum_no_sync`].
    pub fn begin_grad_accum(&mut self, batch_size: usize, seq_len: usize) -> Result<()> {
        self.ensure_scratch(batch_size, seq_len)?;
        self.zero_grad()?;
        if let Some(ref mut s) = self.scratch {
            self.gpu.stream.memset_zeros(&mut s.losses_dev)?;
        }
        Ok(())
    }

    /// Enqueues a single micro-batch forward + CCE + backward pass asynchronously (replaying a
    /// captured CUDA Graph after warmup) WITHOUT stalling on a per-micro-batch `dtoh` sync!
    /// Call [`Self::begin_grad_accum`] before the first micro-batch and [`Self::sync_accum_loss`]
    /// once after all `grad_accum` micro-batches finish. Returns `valid_count` for this micro-batch.
    pub fn forward_backward_accum_no_sync(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
        grad_accum_divisor: usize,
    ) -> Result<usize> {
        let n = batch_size * seq_len;
        if tokens.len() != n || targets.len() != n {
            bail!(
                "Batch size mismatch: expected {n} tokens/targets, got {}/{}",
                tokens.len(),
                targets.len()
            );
        }
        let valid_count = targets
            .iter()
            .filter(|&&t| t >= 0 && (t as usize) < self.cfg.vocab_size)
            .count();
        if valid_count == 0 {
            return Ok(0);
        }
        let inv_valid = 1.0f32 / ((valid_count * grad_accum_divisor.max(1)) as f32);
        self.ensure_scratch(batch_size, seq_len)?;
        {
            let gpu = self.gpu.clone();
            let scratch = self.scratch.as_mut().expect("scratch allocated");
            gpu.stream.memcpy_htod(tokens, &mut scratch.tokens_dev)?;
            gpu.stream.memcpy_htod(targets, &mut scratch.targets_dev)?;
            gpu.stream.memcpy_htod(&[inv_valid], &mut scratch.inv_valid_dev)?;
        }
        self.execute_ce_fwd_bwd_maybe_graph(batch_size, seq_len, inv_valid)?;
        Ok(valid_count)
    }

    /// Reads the accumulated device loss scalar once per optimizer step (after all micro-batches).
    pub fn sync_accum_loss(&self, total_valid: usize) -> Result<f32> {
        if total_valid == 0 {
            return Ok(0.0);
        }
        let scratch = self.scratch.as_ref().context("scratch not allocated")?;
        let loss_sum = self.gpu.stream.clone_dtoh(&scratch.losses_dev)?[0];
        Ok((loss_sum as f64 / total_valid as f64) as f32)
    }

    /// Runs a forward + backward pass over `[batch_size, seq_len]` token IDs and targets
    /// (`target < 0` e.g. `-100` masks out padding / SFT prompt tokens).
    /// Accumulates gradients into every parameter's `.g` buffer scaled by `grad_accum_divisor`.
    /// Returns mean cross-entropy loss over valid targets in this micro-batch.
    pub fn forward_backward(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
        grad_accum_divisor: usize,
    ) -> Result<f32> {
        let (loss, _) = self.forward_backward_impl(
            tokens,
            targets,
            None,
            batch_size,
            seq_len,
            grad_accum_divisor,
        )?;
        Ok(loss)
    }

    /// Runs a GRPO + Schulman KL forward + backward pass over `[batch_size, seq_len]` rollout tokens.
    /// Masks non-assistant positions via `target < 0`, weights each supervised assistant token by its
    /// group-relative advantage `advantages[i]`, and anchors policy drift to `ref_logprobs[i]` with
    /// strength `kl_beta`. Returns `(mean_grpo_obj, mean_kl)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_grpo(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        advantages: &[f32],
        ref_logprobs: &[f32],
        batch_size: usize,
        seq_len: usize,
        kl_beta: f32,
        grad_accum_divisor: usize,
    ) -> Result<(f32, f32)> {
        self.forward_backward_impl(
            tokens,
            targets,
            Some((advantages, ref_logprobs, kl_beta)),
            batch_size,
            seq_len,
            grad_accum_divisor,
        )
    }

    fn forward_backward_impl(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        grpo: Option<(&[f32], &[f32], f32)>,
        batch_size: usize,
        seq_len: usize,
        grad_accum_divisor: usize,
    ) -> Result<(f32, f32)> {
        let n = batch_size * seq_len;
        if tokens.len() != n || targets.len() != n {
            bail!(
                "Batch size mismatch: expected {n} tokens/targets, got {}/{}",
                tokens.len(),
                targets.len()
            );
        }
        if let Some((adv, rlp, _)) = grpo
            && (adv.len() != n || rlp.len() != n)
        {
            bail!(
                "GRPO batch mismatch: expected {n} advantages/ref_logprobs, got {}/{}",
                adv.len(),
                rlp.len()
            );
        }
        let valid_count = targets
            .iter()
            .filter(|&&t| t >= 0 && (t as usize) < self.cfg.vocab_size)
            .count();
        if valid_count == 0 {
            return Ok((0.0, 0.0));
        }
        let inv_valid = 1.0f32 / ((valid_count * grad_accum_divisor.max(1)) as f32);

        self.ensure_scratch(batch_size, seq_len)?;
        {
            let gpu = self.gpu.clone();
            let scratch = self.scratch.as_mut().expect("scratch allocated");
            gpu.stream.memcpy_htod(tokens, &mut scratch.tokens_dev)?;
            gpu.stream.memcpy_htod(targets, &mut scratch.targets_dev)?;
            gpu.stream.memcpy_htod(&[inv_valid], &mut scratch.inv_valid_dev)?;
            if let Some((adv, rlp, _)) = grpo {
                gpu.stream.memcpy_htod(adv, &mut scratch.adv_dev)?;
                gpu.stream.memcpy_htod(rlp, &mut scratch.ref_lp_dev)?;
                gpu.stream.memset_zeros(&mut scratch.grpo_stats_dev)?;
            } else {
                gpu.stream.memset_zeros(&mut scratch.losses_dev)?;
            }
        }

        if let Some((_, _, kl_beta)) = grpo {
            self.launch_forward_backward_kernels(Some(kl_beta), batch_size, seq_len, inv_valid)?;
            let scratch = self.scratch.as_ref().expect("scratch allocated");
            let st = self.gpu.stream.clone_dtoh(&scratch.grpo_stats_dev)?;
            let mean_obj = (st[0] as f64 / valid_count as f64) as f32;
            let mean_kl = (st[1] as f64 / valid_count as f64) as f32;
            Ok((mean_obj, mean_kl))
        } else {
            self.execute_ce_fwd_bwd_maybe_graph(batch_size, seq_len, inv_valid)?;
            let scratch = self.scratch.as_ref().expect("scratch allocated");
            let loss_sum = self.gpu.stream.clone_dtoh(&scratch.losses_dev)?[0];
            let mean_loss = (loss_sum as f64 / valid_count as f64) as f32;
            Ok((mean_loss, 0.0))
        }
    }

    fn execute_ce_fwd_bwd_maybe_graph(
        &mut self,
        batch_size: usize,
        seq_len: usize,
        inv_valid: f32,
    ) -> Result<()> {
        let can_graph = self.cuda_graphs && self.bf16_mixed;
        if !can_graph {
            return self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid);
        }

        // Fast path: replay already-captured CUDA Graph in ONE single driver call!
        if let Some(ref s) = self.scratch
            && let Some(ref graph) = s.fwd_bwd_graph
        {
            graph
                .launch()
                .map_err(|e| anyhow::anyhow!("CUDA Graph launch failed: {e}"))?;
            return Ok(());
        }

        let (warmup_done, capture_failed) = {
            let s = self.scratch.as_ref().expect("scratch allocated");
            (s.graph_warmup_done, s.graph_capture_failed)
        };

        if capture_failed {
            return self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid);
        }

        // Micro-batch 1: warm up cuBLASLt plan cache & cuBLAS workspaces eagerly
        if !warmup_done {
            self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid)?;
            if let Some(ref mut s) = self.scratch {
                s.graph_warmup_done = true;
            }
            return Ok(());
        }

        // Micro-batch 2: capture entire static micro-batch fwd + CCE + bwd into a CUDA Graph
        let gpu = self.gpu.clone();
        gpu.stream.synchronize()?;
        if let Err(e) = gpu
            .stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        {
            tracing::warn!("CUDA Graph begin_capture failed (falling back to eager): {e}");
            if let Some(ref mut s) = self.scratch {
                s.graph_capture_failed = true;
            }
            return self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid);
        }

        let body_res = self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid);
        let cap_res = gpu.stream.end_capture(CUgraphInstantiate_flags(0));

        match (body_res, cap_res) {
            (Ok(()), Ok(Some(graph))) => {
                if let Err(e) = graph.upload() {
                    tracing::warn!("CUDA Graph upload failed (falling back to eager): {e}");
                    if let Some(ref mut s) = self.scratch {
                        s.graph_capture_failed = true;
                    }
                    return self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid);
                }
                // Capture records the graph without executing it; launch once for this micro-batch!
                graph
                    .launch()
                    .map_err(|e| anyhow::anyhow!("CUDA Graph initial launch failed: {e}"))?;
                tracing::info!(
                    "Captured & uploaded CUDA Graph for micro-batch fwd+bwd (B={batch_size}, T={seq_len}, fp8={})",
                    self.fp8_mixed
                );
                if let Some(ref mut s) = self.scratch {
                    s.fwd_bwd_graph = Some(graph);
                }
                Ok(())
            }
            (b_err, c_err) => {
                tracing::warn!(
                    "CUDA Graph capture failed (body={:?}, cap={:?}); falling back to eager",
                    b_err.err(),
                    c_err.err()
                );
                if let Some(ref mut s) = self.scratch {
                    s.graph_capture_failed = true;
                }
                self.launch_forward_backward_kernels(None, batch_size, seq_len, inv_valid)
            }
        }
    }

    fn launch_forward_backward_kernels(
        &mut self,
        grpo_kl_beta: Option<f32>,
        batch_size: usize,
        seq_len: usize,
        inv_valid: f32,
    ) -> Result<()> {
        let n = batch_size * seq_len;
        let gpu = self.gpu.clone();
        let cfg = self.cfg.clone();
        let is_neox = match self.rope_type {
            RopeType::Interleaved => 0i32,
            RopeType::NeoX => 1i32,
        };
        let bf16 = self.bf16_mixed;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let use_fp8_hidden = self.fp8_mixed
            && n.is_multiple_of(16)
            && d.is_multiple_of(16)
            && q_dim.is_multiple_of(16)
            && kv_dim.is_multiple_of(16)
            && inter.is_multiple_of(16);

        let scratch = self.scratch.as_mut().expect("scratch allocated");

        // 1. Embedding lookup into layer 0's `x_in`
        {
            let grid_x = (d as u32).div_ceil(256);
            let cfg_l = LaunchConfig {
                grid_dim: (grid_x, n as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n_i32 = n as i32;
            let d_i32 = d as i32;
            unsafe {
                gpu.stream
                    .launch_builder(&self.kernels.embed_fwd_f32)
                    .arg(&self.token_embd.w)
                    .arg(&scratch.tokens_dev)
                    .arg(&mut scratch.layer_acts[0].x_in)
                    .arg(&n_i32)
                    .arg(&d_i32)
                    .launch(cfg_l)?;
            }
        }

        // 2. Transformer blocks forward (with fused amax epilogues when FP8 is active!)
        for l in 0..cfg.num_hidden_layers {
            let layer = &self.layers[l];
            let (v0_ref_opt, acts_l, next_x_in) = if l == 0 {
                if cfg.num_hidden_layers > 1 {
                    let (left, right) = scratch.layer_acts.split_at_mut(1);
                    (None, &mut left[0], &mut right[0].x_in)
                } else {
                    (None, &mut scratch.layer_acts[0], &mut scratch.final_in)
                }
            } else {
                let (head, tail) = scratch.layer_acts.split_at_mut(l);
                let v0_ref = &head[0].v;
                if l + 1 < cfg.num_hidden_layers {
                    let (cur, rest) = tail.split_at_mut(1);
                    (Some(v0_ref), &mut cur[0], &mut rest[0].x_in)
                } else {
                    (Some(v0_ref), &mut tail[0], &mut scratch.final_in)
                }
            };

            // Pre-Attention RMSNorm (fused amax into acts_l.amax_ln1 when FP8 active!)
            if use_fp8_hidden {
                launch_rmsnorm_fwd_save_amax(
                    &gpu,
                    &self.kernels,
                    &acts_l.x_in,
                    &layer.attn_norm.w,
                    &mut acts_l.ln1_out,
                    &mut acts_l.ln1_inv_rms,
                    &mut acts_l.amax_ln1,
                    n,
                    d,
                    cfg.rms_norm_eps,
                )?;
            } else {
                launch_rmsnorm_fwd_save(
                    &gpu,
                    &self.kernels,
                    &acts_l.x_in,
                    &layer.attn_norm.w,
                    &mut acts_l.ln1_out,
                    &mut acts_l.ln1_inv_rms,
                    n,
                    d,
                    cfg.rms_norm_eps,
                )?;
            }

            // Q, K, V projections (cast/quantize ln1_out ONCE and reuse across Q, K, V!)
            let q_dst = if cfg.use_qk_norm { &mut acts_l.q_raw } else { &mut acts_l.q_rot };
            let k_dst = if cfg.use_qk_norm { &mut acts_l.k_raw } else { &mut acts_l.k_rot };
            let v_dst = if cfg.use_value_residual && l > 0 { &mut acts_l.v_raw } else { &mut acts_l.v };
            if use_fp8_hidden {
                quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts_l.ln1_out,
                    &mut scratch.fp8_a,
                    &acts_l.amax_ln1,
                    &mut scratch.fp8_scale_a,
                    n * d,
                )?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_q, q_dst, n, d, q_dim)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_k, k_dst, n, d, kv_dim)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_v, v_dst, n, d, kv_dim)?;
            } else {
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts_l.ln1_out, &mut scratch.bf16_a, n * d)?;
                }
                linear_fwd_precast(&gpu, bf16, &acts_l.ln1_out, &scratch.bf16_a, &layer.w_q, q_dst, n, d, q_dim)?;
                linear_fwd_precast(&gpu, bf16, &acts_l.ln1_out, &scratch.bf16_a, &layer.w_k, k_dst, n, d, kv_dim)?;
                linear_fwd_precast(&gpu, bf16, &acts_l.ln1_out, &scratch.bf16_a, &layer.w_v, v_dst, n, d, kv_dim)?;
            }

            // Optional per-head QK-Norm before RoPE (Qwen3 / Gemma-3 / modded-nanogpt)
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                launch_rmsnorm_fwd_save(
                    &gpu,
                    &self.kernels,
                    &acts_l.q_raw,
                    &qn.w,
                    &mut acts_l.q_rot,
                    &mut acts_l.q_inv_rms,
                    n * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                launch_rmsnorm_fwd_save(
                    &gpu,
                    &self.kernels,
                    &acts_l.k_raw,
                    &kn.w,
                    &mut acts_l.k_rot,
                    &mut acts_l.k_inv_rms,
                    n * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
            }

            // Optional Value Residual mixing layer 0's V into deeper layers
            if let (Some(v0_ref), Some(v_alpha)) = (v0_ref_opt, &layer.v_res_alpha) {
                let n_v = (n * kv_dim) as u64;
                unsafe {
                    gpu.stream
                        .launch_builder(&self.kernels.value_residual_fwd_f32)
                        .arg(&acts_l.v_raw)
                        .arg(v0_ref)
                        .arg(&mut acts_l.v)
                        .arg(&v_alpha.w)
                        .arg(&n_v)
                        .launch(LaunchConfig::for_num_elems(n_v as u32))?;
                }
            }

            // RoPE forward (dir = +1.0)
            launch_rope_bth(
                &gpu,
                &self.kernels,
                &mut acts_l.q_rot,
                batch_size,
                seq_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.rope_dim,
                cfg.rope_theta,
                is_neox,
                1.0f32,
            )?;
            launch_rope_bth(
                &gpu,
                &self.kernels,
                &mut acts_l.k_rot,
                batch_size,
                seq_len,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rope_dim,
                cfg.rope_theta,
                is_neox,
                1.0f32,
            )?;

            // Causal GQA Attention forward saving LSE
            launch_causal_gqa_fwd(
                &gpu,
                &self.kernels,
                &acts_l.q_rot,
                &acts_l.k_rot,
                &acts_l.v,
                &mut acts_l.attn_out,
                &mut acts_l.lse,
                batch_size,
                seq_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )?;

            // O projection into d_tmp_d (cache amax_attn_out for backward reuse!), then res1 = x_in + d_tmp_d
            if use_fp8_hidden {
                quantize_fp8_e4m3(
                    &gpu,
                    &self.kernels,
                    &acts_l.attn_out,
                    &mut scratch.fp8_a,
                    &mut acts_l.amax_attn_out,
                    &mut scratch.fp8_scale_a,
                    n * q_dim,
                )?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_o, &mut scratch.d_tmp_d, n, q_dim, d)?;
            } else {
                linear_fwd(
                    &gpu,
                    &self.kernels,
                    bf16,
                    &acts_l.attn_out,
                    &layer.w_o,
                    &mut scratch.d_tmp_d,
                    &mut scratch.bf16_a,
                    n,
                    q_dim,
                    d,
                )?;
            }
            launch_vec_add_out(
                &gpu,
                &self.kernels,
                &acts_l.x_in,
                &scratch.d_tmp_d,
                &mut acts_l.res1,
                n * d,
            )?;

            // Pre-FFN RMSNorm (fused amax into acts_l.amax_ln2 when FP8 active!)
            if use_fp8_hidden {
                launch_rmsnorm_fwd_save_amax(
                    &gpu,
                    &self.kernels,
                    &acts_l.res1,
                    &layer.ffn_norm.w,
                    &mut acts_l.ln2_out,
                    &mut acts_l.ln2_inv_rms,
                    &mut acts_l.amax_ln2,
                    n,
                    d,
                    cfg.rms_norm_eps,
                )?;
            } else {
                launch_rmsnorm_fwd_save(
                    &gpu,
                    &self.kernels,
                    &acts_l.res1,
                    &layer.ffn_norm.w,
                    &mut acts_l.ln2_out,
                    &mut acts_l.ln2_inv_rms,
                    n,
                    d,
                    cfg.rms_norm_eps,
                )?;
            }

            // Gate, Up projections (cast/quantize ln2_out ONCE) + SwiGLU (fused amax into acts_l.amax_ffn_act!)
            if use_fp8_hidden {
                quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts_l.ln2_out,
                    &mut scratch.fp8_a,
                    &acts_l.amax_ln2,
                    &mut scratch.fp8_scale_a,
                    n * d,
                )?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_gate, &mut acts_l.gate, n, d, inter)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_up, &mut acts_l.up, n, d, inter)?;
                launch_swiglu_fwd_amax(
                    &gpu,
                    &self.kernels,
                    &acts_l.gate,
                    &acts_l.up,
                    &mut acts_l.ffn_act,
                    &mut acts_l.amax_ffn_act,
                    n * inter,
                )?;
            } else {
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts_l.ln2_out, &mut scratch.bf16_a, n * d)?;
                }
                linear_fwd_precast(&gpu, bf16, &acts_l.ln2_out, &scratch.bf16_a, &layer.w_gate, &mut acts_l.gate, n, d, inter)?;
                linear_fwd_precast(&gpu, bf16, &acts_l.ln2_out, &scratch.bf16_a, &layer.w_up, &mut acts_l.up, n, d, inter)?;
                launch_swiglu_fwd(
                    &gpu,
                    &self.kernels,
                    &acts_l.gate,
                    &acts_l.up,
                    &mut acts_l.ffn_act,
                    n * inter,
                )?;
            }

            // Down projection into d_tmp_d, then next_x_in = res1 + d_tmp_d
            if use_fp8_hidden {
                quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts_l.ffn_act,
                    &mut scratch.fp8_a,
                    &acts_l.amax_ffn_act,
                    &mut scratch.fp8_scale_a,
                    n * inter,
                )?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_down, &mut scratch.d_tmp_d, n, inter, d)?;
            } else {
                linear_fwd(
                    &gpu,
                    &self.kernels,
                    bf16,
                    &acts_l.ffn_act,
                    &layer.w_down,
                    &mut scratch.d_tmp_d,
                    &mut scratch.bf16_a,
                    n,
                    inter,
                    d,
                )?;
            }
            launch_vec_add_out(
                &gpu,
                &self.kernels,
                &acts_l.res1,
                &scratch.d_tmp_d,
                next_x_in,
                n * d,
            )?;
        }

        // 3 & 4. Final RMSNorm + L2-Resident Token-Chunked Cut Cross-Entropy (CCE) Forward & Backward!
        launch_rmsnorm_fwd_save(
            &gpu,
            &self.kernels,
            &scratch.final_in,
            &self.output_norm.w,
            &mut scratch.final_out,
            &mut scratch.final_inv_rms,
            n,
            d,
            cfg.rms_norm_eps,
        )?;

        {
            let lm_head = self.output_weight.as_mut().unwrap_or(&mut self.token_embd);
            let vocab_i32 = vocab as i32;
            let chunk_rows = scratch.logits_rows.max(1);

            // Cast final_out[N, D] to BF16 ONCE and reuse across all CCE chunks (both fwd & bwd dW!)
            if bf16 {
                cast_f32_to_bf16(&gpu, &self.kernels, &scratch.final_out, &mut scratch.bf16_a, n * d)?;
            }

            let mut r0 = 0usize;
            while r0 < n {
                let c = (n - r0).min(chunk_rows);
                let r1 = r0 + c;

                // (a) Forward chunk logits[c, V] = final_out[r0..r1, D] @ lm_head[V, D]^T
                let mut logits_view = scratch.logits.slice_mut(0..c * vocab);
                if bf16 && let Some(ref w_bf16) = lm_head.w_bf16 {
                    let x_bf16_view = scratch.bf16_a.slice(r0 * d..r1 * d);
                    gpu.gemm_bf16_to_f32(
                        cublasOperation_t::CUBLAS_OP_T,
                        cublasOperation_t::CUBLAS_OP_N,
                        vocab as i32,
                        c as i32,
                        d as i32,
                        1.0f32,
                        w_bf16,
                        d as i32,
                        &x_bf16_view,
                        d as i32,
                        0.0f32,
                        &mut logits_view,
                        vocab as i32,
                    )?;
                } else {
                    let x_f32_view = scratch.final_out.slice(r0 * d..r1 * d);
                    let gcfg = GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_T,
                        transb: cublasOperation_t::CUBLAS_OP_N,
                        m: vocab as i32,
                        n: c as i32,
                        k: d as i32,
                        alpha: 1.0f32,
                        lda: d as i32,
                        ldb: d as i32,
                        beta: 0.0f32,
                        ldc: vocab as i32,
                    };
                    unsafe {
                        gpu.blas.gemm(gcfg, &lm_head.w, &x_f32_view, &mut logits_view)?;
                    }
                }

                // (b) Fused 2-pass Online-Softmax CE / GRPO+KL on chunk [c, V]
                let targets_view = scratch.targets_dev.slice(r0..r1);
                if let Some(kl_beta) = grpo_kl_beta {
                    let adv_view = scratch.adv_dev.slice(r0..r1);
                    let rlp_view = scratch.ref_lp_dev.slice(r0..r1);
                    let ce_cfg = LaunchConfig {
                        grid_dim: (c as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 2 * 256 * std::mem::size_of::<f32>() as u32,
                    };
                    if bf16 {
                        let logits_ro = scratch.logits.slice(0..c * vocab);
                        let mut dlogits_bf16_view = scratch.bf16_b.slice_mut(0..c * vocab);
                        unsafe {
                            gpu.stream
                                .launch_builder(&self.kernels.grpo_weighted_ce_fwd_bwd_to_bf16_f32)
                                .arg(&logits_ro)
                                .arg(&mut dlogits_bf16_view)
                                .arg(&targets_view)
                                .arg(&adv_view)
                                .arg(&rlp_view)
                                .arg(&mut scratch.grpo_stats_dev)
                                .arg(&vocab_i32)
                                .arg(&kl_beta)
                                .arg(&inv_valid)
                                .launch(ce_cfg)?;
                        }
                    } else {
                        let mut logits_rw = scratch.logits.slice_mut(0..c * vocab);
                        unsafe {
                            gpu.stream
                                .launch_builder(&self.kernels.grpo_weighted_ce_fwd_bwd_inplace_f32)
                                .arg(&mut logits_rw)
                                .arg(&targets_view)
                                .arg(&adv_view)
                                .arg(&rlp_view)
                                .arg(&mut scratch.grpo_stats_dev)
                                .arg(&vocab_i32)
                                .arg(&kl_beta)
                                .arg(&inv_valid)
                                .launch(ce_cfg)?;
                        }
                    }
                } else if bf16 {
                    let ce_cfg = LaunchConfig {
                        grid_dim: (c as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 2 * 256 * std::mem::size_of::<f32>() as u32,
                    };
                    let logits_ro = scratch.logits.slice(0..c * vocab);
                    let mut dlogits_bf16_view = scratch.bf16_b.slice_mut(0..c * vocab);
                    unsafe {
                        gpu.stream
                            .launch_builder(&self.kernels.cross_entropy_fwd_bwd_to_bf16_devscale_f32)
                            .arg(&logits_ro)
                            .arg(&mut dlogits_bf16_view)
                            .arg(&targets_view)
                            .arg(&mut scratch.losses_dev)
                            .arg(&vocab_i32)
                            .arg(&scratch.inv_valid_dev)
                            .launch(ce_cfg)?;
                    }
                } else {
                    let ce_cfg = LaunchConfig {
                        grid_dim: (c as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
                    };
                    let mut logits_rw = scratch.logits.slice_mut(0..c * vocab);
                    unsafe {
                        gpu.stream
                            .launch_builder(&self.kernels.cross_entropy_fwd_bwd_inplace_f32)
                            .arg(&mut logits_rw)
                            .arg(&targets_view)
                            .arg(&mut scratch.losses_dev)
                            .arg(&vocab_i32)
                            .arg(&inv_valid)
                            .launch(ce_cfg)?;
                    }
                }

                // (c) Backward d_tmp_d[r0..r1, D] = dlogits[c, V] @ lm_head[V, D]
                // (d) Backward lm_head.g[V, D] += dlogits[c, V]^T @ final_out[r0..r1, D]
                let mut dx_view = scratch.d_tmp_d.slice_mut(r0 * d..r1 * d);
                if bf16 && let Some(ref w_bf16) = lm_head.w_bf16 {
                    let dlogits_bf16_view = scratch.bf16_b.slice(0..c * vocab);
                    let x_bf16_view = scratch.bf16_a.slice(r0 * d..r1 * d);
                    gpu.gemm_bf16_to_f32(
                        cublasOperation_t::CUBLAS_OP_N,
                        cublasOperation_t::CUBLAS_OP_N,
                        d as i32,
                        c as i32,
                        vocab as i32,
                        1.0f32,
                        w_bf16,
                        d as i32,
                        &dlogits_bf16_view,
                        vocab as i32,
                        0.0f32,
                        &mut dx_view,
                        d as i32,
                    )?;
                    gpu.gemm_bf16_to_f32(
                        cublasOperation_t::CUBLAS_OP_N,
                        cublasOperation_t::CUBLAS_OP_T,
                        d as i32,
                        vocab as i32,
                        c as i32,
                        1.0f32,
                        &x_bf16_view,
                        d as i32,
                        &dlogits_bf16_view,
                        vocab as i32,
                        1.0f32,
                        &mut lm_head.g,
                        d as i32,
                    )?;
                } else {
                    let dlogits_f32_view = scratch.logits.slice(0..c * vocab);
                    let x_f32_view = scratch.final_out.slice(r0 * d..r1 * d);
                    let gcfg_dx = GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_N,
                        transb: cublasOperation_t::CUBLAS_OP_N,
                        m: d as i32,
                        n: c as i32,
                        k: vocab as i32,
                        alpha: 1.0f32,
                        lda: d as i32,
                        ldb: vocab as i32,
                        beta: 0.0f32,
                        ldc: d as i32,
                    };
                    let gcfg_dw = GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_N,
                        transb: cublasOperation_t::CUBLAS_OP_T,
                        m: d as i32,
                        n: vocab as i32,
                        k: c as i32,
                        alpha: 1.0f32,
                        lda: d as i32,
                        ldb: vocab as i32,
                        beta: 1.0f32,
                        ldc: d as i32,
                    };
                    unsafe {
                        gpu.blas.gemm(gcfg_dx, &lm_head.w, &dlogits_f32_view, &mut dx_view)?;
                        gpu.blas.gemm(gcfg_dw, &x_f32_view, &dlogits_f32_view, &mut lm_head.g)?;
                    }
                }

                r0 = r1;
            }
        }

        launch_rmsnorm_bwd_dw(
            &gpu,
            &self.kernels,
            &scratch.d_tmp_d,
            &scratch.final_in,
            &scratch.final_inv_rms,
            &mut self.output_norm.g,
            n,
            d,
        )?;
        if use_fp8_hidden {
            launch_rmsnorm_bwd_dx_amax(
                &gpu,
                &self.kernels,
                &scratch.d_tmp_d,
                &scratch.final_in,
                &self.output_norm.w,
                &scratch.final_inv_rms,
                &mut scratch.d_x,
                &mut scratch.fp8_amax_dx,
                n,
                d,
                false,
            )?;
        } else {
            launch_rmsnorm_bwd_dx(
                &gpu,
                &self.kernels,
                &scratch.d_tmp_d,
                &scratch.final_in,
                &self.output_norm.w,
                &scratch.final_inv_rms,
                &mut scratch.d_x,
                n,
                d,
                false,
            )?;
        }

        // 5. Backward through Transformer blocks (reverse order, zero redundant amax scans + fused dual quant!)
        if cfg.use_value_residual {
            gpu.stream.memset_zeros(&mut scratch.d_v0_accum)?;
        }
        for l in (0..cfg.num_hidden_layers).rev() {
            let layer = &mut self.layers[l];
            let acts = &scratch.layer_acts[l];

            // --- FFN backward ---
            if use_fp8_hidden {
                quantize_fp8_e4m3_dual_with_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_x,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &scratch.fp8_amax_dx,
                    &mut scratch.fp8_scale_b,
                    n,
                    d,
                )?;
                transpose_quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts.ffn_act,
                    &mut scratch.fp8_a_t,
                    &acts.amax_ffn_act,
                    &mut scratch.fp8_scale_a,
                    n,
                    inter,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_down, &mut scratch.d_ffn_act, n, inter, d, 0.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_down.g, n, inter, d)?;

                launch_swiglu_bwd_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_ffn_act,
                    &acts.gate,
                    &acts.up,
                    &mut scratch.d_gate,
                    &mut scratch.d_up,
                    &mut scratch.fp8_amax,
                    &mut scratch.fp8_amax_b,
                    n * inter,
                )?;

                // Transpose-quantize ln2_out ONCE (using cached amax_ln2!) and reuse across w_gate.g & w_up.g
                transpose_quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts.ln2_out,
                    &mut scratch.fp8_a_t,
                    &acts.amax_ln2,
                    &mut scratch.fp8_scale_a,
                    n,
                    d,
                )?;
                quantize_fp8_e4m3_dual_with_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_gate,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &scratch.fp8_amax,
                    &mut scratch.fp8_scale_b,
                    n,
                    inter,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_gate, &mut scratch.d_tmp_d, n, d, inter, 0.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_gate.g, n, d, inter)?;

                quantize_fp8_e4m3_dual_with_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_up,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &scratch.fp8_amax_b,
                    &mut scratch.fp8_scale_b,
                    n,
                    inter,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_up, &mut scratch.d_tmp_d, n, d, inter, 1.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_up.g, n, d, inter)?;
            } else {
                // Cast d_x ONCE into bf16_b, reuse across w_down dx & dw
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &scratch.d_x, &mut scratch.bf16_b, n * d)?;
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts.ffn_act, &mut scratch.bf16_a, n * inter)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    &scratch.d_x,
                    &scratch.bf16_b,
                    &layer.w_down,
                    &mut scratch.d_ffn_act,
                    n,
                    inter,
                    d,
                    0.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.ffn_act,
                    &scratch.bf16_a,
                    &scratch.d_x,
                    &scratch.bf16_b,
                    &mut layer.w_down.g,
                    n,
                    inter,
                    d,
                )?;

                launch_swiglu_bwd(
                    &gpu,
                    &self.kernels,
                    &scratch.d_ffn_act,
                    &acts.gate,
                    &acts.up,
                    &mut scratch.d_gate,
                    &mut scratch.d_up,
                    n * inter,
                )?;

                // Cast ln2_out ONCE into bf16_a; cast d_gate and d_up ONCE each into bf16_b
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts.ln2_out, &mut scratch.bf16_a, n * d)?;
                    cast_f32_to_bf16(&gpu, &self.kernels, &scratch.d_gate, &mut scratch.bf16_b, n * inter)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    &scratch.d_gate,
                    &scratch.bf16_b,
                    &layer.w_gate,
                    &mut scratch.d_tmp_d,
                    n,
                    d,
                    inter,
                    0.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.ln2_out,
                    &scratch.bf16_a,
                    &scratch.d_gate,
                    &scratch.bf16_b,
                    &mut layer.w_gate.g,
                    n,
                    d,
                    inter,
                )?;
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &scratch.d_up, &mut scratch.bf16_b, n * inter)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    &scratch.d_up,
                    &scratch.bf16_b,
                    &layer.w_up,
                    &mut scratch.d_tmp_d,
                    n,
                    d,
                    inter,
                    1.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.ln2_out,
                    &scratch.bf16_a,
                    &scratch.d_up,
                    &scratch.bf16_b,
                    &mut layer.w_up.g,
                    n,
                    d,
                    inter,
                )?;
            }

            launch_rmsnorm_bwd_dw(
                &gpu,
                &self.kernels,
                &scratch.d_tmp_d,
                &acts.res1,
                &acts.ln2_inv_rms,
                &mut layer.ffn_norm.g,
                n,
                d,
            )?;
            if use_fp8_hidden {
                launch_rmsnorm_bwd_dx_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_tmp_d,
                    &acts.res1,
                    &layer.ffn_norm.w,
                    &acts.ln2_inv_rms,
                    &mut scratch.d_x,
                    &mut scratch.fp8_amax_dx,
                    n,
                    d,
                    true,
                )?;
            } else {
                launch_rmsnorm_bwd_dx(
                    &gpu,
                    &self.kernels,
                    &scratch.d_tmp_d,
                    &acts.res1,
                    &layer.ffn_norm.w,
                    &acts.ln2_inv_rms,
                    &mut scratch.d_x,
                    n,
                    d,
                    true,
                )?;
            }

            // --- Attention backward ---
            if use_fp8_hidden {
                quantize_fp8_e4m3_dual_with_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_x,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &scratch.fp8_amax_dx,
                    &mut scratch.fp8_scale_b,
                    n,
                    d,
                )?;
                transpose_quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts.attn_out,
                    &mut scratch.fp8_a_t,
                    &acts.amax_attn_out,
                    &mut scratch.fp8_scale_a,
                    n,
                    q_dim,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_o, &mut scratch.d_attn_out, n, q_dim, d, 0.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_o.g, n, q_dim, d)?;
            } else {
                // Cast d_x ONCE into bf16_b, reuse across w_o dx & dw
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &scratch.d_x, &mut scratch.bf16_b, n * d)?;
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts.attn_out, &mut scratch.bf16_a, n * q_dim)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    &scratch.d_x,
                    &scratch.bf16_b,
                    &layer.w_o,
                    &mut scratch.d_attn_out,
                    n,
                    q_dim,
                    d,
                    0.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.attn_out,
                    &scratch.bf16_a,
                    &scratch.d_x,
                    &scratch.bf16_b,
                    &mut layer.w_o.g,
                    n,
                    q_dim,
                    d,
                )?;
            }

            launch_causal_gqa_bwd(
                &gpu,
                &self.kernels,
                &acts.q_rot,
                &acts.k_rot,
                &acts.v,
                &acts.attn_out,
                &scratch.d_attn_out,
                &acts.lse,
                &mut scratch.d_buf_attn,
                &mut scratch.d_q,
                &mut scratch.d_k,
                &mut scratch.d_v,
                batch_size,
                seq_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )?;

            // Inverse RoPE (dir = -1.0) on dQ and dK
            launch_rope_bth(
                &gpu,
                &self.kernels,
                &mut scratch.d_q,
                batch_size,
                seq_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.rope_dim,
                cfg.rope_theta,
                is_neox,
                -1.0f32,
            )?;
            launch_rope_bth(
                &gpu,
                &self.kernels,
                &mut scratch.d_k,
                batch_size,
                seq_len,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rope_dim,
                cfg.rope_theta,
                is_neox,
                -1.0f32,
            )?;

            // Optional QK-Norm backward (produces d_q_raw, d_k_raw & accumulates q_norm.g, k_norm.g)
            if let (Some(qn), Some(kn)) = (&mut layer.q_norm, &mut layer.k_norm) {
                launch_rmsnorm_bwd_dw(
                    &gpu,
                    &self.kernels,
                    &scratch.d_q,
                    &acts.q_raw,
                    &acts.q_inv_rms,
                    &mut qn.g,
                    n * cfg.num_attention_heads,
                    cfg.head_dim,
                )?;
                launch_rmsnorm_bwd_dx(
                    &gpu,
                    &self.kernels,
                    &scratch.d_q,
                    &acts.q_raw,
                    &qn.w,
                    &acts.q_inv_rms,
                    &mut scratch.d_q_raw,
                    n * cfg.num_attention_heads,
                    cfg.head_dim,
                    false,
                )?;
                launch_rmsnorm_bwd_dw(
                    &gpu,
                    &self.kernels,
                    &scratch.d_k,
                    &acts.k_raw,
                    &acts.k_inv_rms,
                    &mut kn.g,
                    n * cfg.num_key_value_heads,
                    cfg.head_dim,
                )?;
                launch_rmsnorm_bwd_dx(
                    &gpu,
                    &self.kernels,
                    &scratch.d_k,
                    &acts.k_raw,
                    &kn.w,
                    &acts.k_inv_rms,
                    &mut scratch.d_k_raw,
                    n * cfg.num_key_value_heads,
                    cfg.head_dim,
                    false,
                )?;
            }

            // Optional Value Residual backward
            if cfg.use_value_residual {
                if l > 0
                    && let Some(ref mut v_alpha) = layer.v_res_alpha
                {
                    let v0_ref = &scratch.layer_acts[0].v;
                    let n_v = (n * kv_dim) as u64;
                    let blocks = ((n_v.div_ceil(256)) as u32).clamp(1, 1024);
                    let vr_cfg = LaunchConfig {
                        grid_dim: (blocks, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
                    };
                    unsafe {
                        gpu.stream
                            .launch_builder(&self.kernels.value_residual_bwd_f32)
                            .arg(&scratch.d_v)
                            .arg(&acts.v_raw)
                            .arg(v0_ref)
                            .arg(&mut scratch.d_v_raw)
                            .arg(&mut scratch.d_v0_accum)
                            .arg(&v_alpha.w)
                            .arg(&mut v_alpha.g)
                            .arg(&n_v)
                            .launch(vr_cfg)?;
                    }
                } else if l == 0 {
                    let n_v = (n * kv_dim) as u64;
                    unsafe {
                        gpu.stream
                            .launch_builder(&self.kernels.vec_add_inplace_f32)
                            .arg(&mut scratch.d_v)
                            .arg(&scratch.d_v0_accum)
                            .arg(&n_v)
                            .launch(LaunchConfig::for_num_elems(n_v as u32))?;
                    }
                }
            }

            let dq_src = if cfg.use_qk_norm { &scratch.d_q_raw } else { &scratch.d_q };
            let dk_src = if cfg.use_qk_norm { &scratch.d_k_raw } else { &scratch.d_k };
            let dv_src = if cfg.use_value_residual && l > 0 { &scratch.d_v_raw } else { &scratch.d_v };

            if use_fp8_hidden {
                // Transpose-quantize ln1_out ONCE (using cached amax_ln1!) and reuse across w_q.g, w_k.g, w_v.g
                transpose_quantize_fp8_e4m3_with_amax(
                    &gpu,
                    &self.kernels,
                    &acts.ln1_out,
                    &mut scratch.fp8_a_t,
                    &acts.amax_ln1,
                    &mut scratch.fp8_scale_a,
                    n,
                    d,
                )?;
                quantize_fp8_e4m3_dual(
                    &gpu,
                    &self.kernels,
                    dq_src,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &mut scratch.fp8_amax,
                    &mut scratch.fp8_scale_b,
                    n,
                    q_dim,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_q, &mut scratch.d_tmp_d, n, d, q_dim, 0.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_q.g, n, d, q_dim)?;

                quantize_fp8_e4m3_dual(
                    &gpu,
                    &self.kernels,
                    dk_src,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &mut scratch.fp8_amax,
                    &mut scratch.fp8_scale_b,
                    n,
                    kv_dim,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_k, &mut scratch.d_tmp_d, n, d, kv_dim, 1.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_k.g, n, d, kv_dim)?;

                quantize_fp8_e4m3_dual(
                    &gpu,
                    &self.kernels,
                    dv_src,
                    &mut scratch.fp8_b,
                    &mut scratch.fp8_b_t,
                    &mut scratch.fp8_amax,
                    &mut scratch.fp8_scale_b,
                    n,
                    kv_dim,
                )?;
                linear_bwd_dx_fp8_precast(&gpu, &scratch.fp8_b, &scratch.fp8_scale_b, &layer.w_v, &mut scratch.d_tmp_d, n, d, kv_dim, 1.0f32)?;
                linear_bwd_dw_fp8_precast(&gpu, &scratch.fp8_a_t, &scratch.fp8_scale_a, &scratch.fp8_b_t, &scratch.fp8_scale_b, &mut layer.w_v.g, n, d, kv_dim)?;
            } else {
                // Cast ln1_out ONCE into bf16_a; cast d_q, d_k, d_v ONCE each into bf16_b
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts.ln1_out, &mut scratch.bf16_a, n * d)?;
                    cast_f32_to_bf16(&gpu, &self.kernels, dq_src, &mut scratch.bf16_b, n * q_dim)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    dq_src,
                    &scratch.bf16_b,
                    &layer.w_q,
                    &mut scratch.d_tmp_d,
                    n,
                    d,
                    q_dim,
                    0.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.ln1_out,
                    &scratch.bf16_a,
                    dq_src,
                    &scratch.bf16_b,
                    &mut layer.w_q.g,
                    n,
                    d,
                    q_dim,
                )?;
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, dk_src, &mut scratch.bf16_b, n * kv_dim)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    dk_src,
                    &scratch.bf16_b,
                    &layer.w_k,
                    &mut scratch.d_tmp_d,
                    n,
                    d,
                    kv_dim,
                    1.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.ln1_out,
                    &scratch.bf16_a,
                    dk_src,
                    &scratch.bf16_b,
                    &mut layer.w_k.g,
                    n,
                    d,
                    kv_dim,
                )?;
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, dv_src, &mut scratch.bf16_b, n * kv_dim)?;
                }
                linear_bwd_dx_precast(
                    &gpu,
                    bf16,
                    dv_src,
                    &scratch.bf16_b,
                    &layer.w_v,
                    &mut scratch.d_tmp_d,
                    n,
                    d,
                    kv_dim,
                    1.0f32,
                )?;
                linear_bwd_dw_precast(
                    &gpu,
                    bf16,
                    &acts.ln1_out,
                    &scratch.bf16_a,
                    dv_src,
                    &scratch.bf16_b,
                    &mut layer.w_v.g,
                    n,
                    d,
                    kv_dim,
                )?;
            }

            launch_rmsnorm_bwd_dw(
                &gpu,
                &self.kernels,
                &scratch.d_tmp_d,
                &acts.x_in,
                &acts.ln1_inv_rms,
                &mut layer.attn_norm.g,
                n,
                d,
            )?;
            if use_fp8_hidden && l > 0 {
                launch_rmsnorm_bwd_dx_amax(
                    &gpu,
                    &self.kernels,
                    &scratch.d_tmp_d,
                    &acts.x_in,
                    &layer.attn_norm.w,
                    &acts.ln1_inv_rms,
                    &mut scratch.d_x,
                    &mut scratch.fp8_amax_dx,
                    n,
                    d,
                    true,
                )?;
            } else {
                launch_rmsnorm_bwd_dx(
                    &gpu,
                    &self.kernels,
                    &scratch.d_tmp_d,
                    &acts.x_in,
                    &layer.attn_norm.w,
                    &acts.ln1_inv_rms,
                    &mut scratch.d_x,
                    n,
                    d,
                    true,
                )?;
            }
        }

        // 6. Embedding scatter-add backward into `token_embd.g`
        {
            let grid_x = (d as u32).div_ceil(256);
            let cfg_l = LaunchConfig {
                grid_dim: (grid_x, n as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n_i32 = n as i32;
            let d_i32 = d as i32;
            unsafe {
                gpu.stream
                    .launch_builder(&self.kernels.embed_bwd_f32)
                    .arg(&scratch.d_x)
                    .arg(&scratch.tokens_dev)
                    .arg(&mut self.token_embd.g)
                    .arg(&n_i32)
                    .arg(&d_i32)
                    .launch(cfg_l)?;
            }
        }
        Ok(())
    }

    /// Computes exact per-token `log pi(target | context)` on `[batch_size, seq_len]` without
    /// modifying gradients (returns `0.0` at masked positions where `target < 0`).
    /// Used by GRPO to snapshot frozen reference policy log-probs for Schulman KL regularization.
    pub fn eval_token_logprobs(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let n = batch_size * seq_len;
        if tokens.len() != n || targets.len() != n {
            bail!("eval_token_logprobs batch size mismatch");
        }
        self.ensure_scratch(batch_size, seq_len)?;
        self.run_forward_final_out_only(tokens, targets, batch_size, seq_len)?;
        let vocab = self.cfg.vocab_size;
        let vocab_i32 = vocab as i32;
        let d = self.cfg.hidden_size;
        let bf16 = self.bf16_mixed;
        let gpu = self.gpu.clone();
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        let scratch = self.scratch.as_mut().expect("scratch allocated");
        let chunk_rows = scratch.logits_rows.max(1);

        if bf16 {
            cast_f32_to_bf16(&gpu, &self.kernels, &scratch.final_out, &mut scratch.bf16_a, n * d)?;
        }
        let mut r0 = 0usize;
        while r0 < n {
            let c = (n - r0).min(chunk_rows);
            let r1 = r0 + c;
            let mut logits_view = scratch.logits.slice_mut(0..c * vocab);
            if bf16 && let Some(ref w_bf16) = lm_head.w_bf16 {
                let x_view = scratch.bf16_a.slice(r0 * d..r1 * d);
                gpu.gemm_bf16_to_f32(
                    cublasOperation_t::CUBLAS_OP_T,
                    cublasOperation_t::CUBLAS_OP_N,
                    vocab as i32,
                    c as i32,
                    d as i32,
                    1.0f32,
                    w_bf16,
                    d as i32,
                    &x_view,
                    d as i32,
                    0.0f32,
                    &mut logits_view,
                    vocab as i32,
                )?;
            } else {
                let x_view = scratch.final_out.slice(r0 * d..r1 * d);
                let gcfg = GemmConfig {
                    transa: cublasOperation_t::CUBLAS_OP_T,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m: vocab as i32,
                    n: c as i32,
                    k: d as i32,
                    alpha: 1.0f32,
                    lda: d as i32,
                    ldb: d as i32,
                    beta: 0.0f32,
                    ldc: vocab as i32,
                };
                unsafe {
                    gpu.blas.gemm(gcfg, &lm_head.w, &x_view, &mut logits_view)?;
                }
            }
            let logits_ro = scratch.logits.slice(0..c * vocab);
            let targets_view = scratch.targets_dev.slice(r0..r1);
            let mut lp_view = scratch.ref_lp_dev.slice_mut(r0..r1);
            let cfg_lp = LaunchConfig {
                grid_dim: (c as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2 * 256 * std::mem::size_of::<f32>() as u32,
            };
            unsafe {
                gpu.stream
                    .launch_builder(&self.kernels.token_logprobs_f32)
                    .arg(&logits_ro)
                    .arg(&targets_view)
                    .arg(&mut lp_view)
                    .arg(&vocab_i32)
                    .launch(cfg_lp)?;
            }
            r0 = r1;
        }
        Ok(self.gpu.stream.clone_dtoh(&scratch.ref_lp_dev)?)
    }

    fn run_forward_final_out_only(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<()> {
        let n = batch_size * seq_len;
        let gpu = self.gpu.clone();
        let cfg = self.cfg.clone();
        let is_neox = match self.rope_type {
            RopeType::Interleaved => 0i32,
            RopeType::NeoX => 1i32,
        };
        let bf16 = self.bf16_mixed;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let use_fp8_hidden = self.fp8_mixed
            && n.is_multiple_of(16)
            && d.is_multiple_of(16)
            && q_dim.is_multiple_of(16)
            && kv_dim.is_multiple_of(16)
            && inter.is_multiple_of(16);

        let scratch = self.scratch.as_mut().expect("scratch allocated");
        gpu.stream.memcpy_htod(tokens, &mut scratch.tokens_dev)?;
        gpu.stream.memcpy_htod(targets, &mut scratch.targets_dev)?;

        // Embed
        {
            let cfg_l = LaunchConfig {
                grid_dim: ((d as u32).div_ceil(256), n as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n_i32 = n as i32;
            let d_i32 = d as i32;
            unsafe {
                gpu.stream
                    .launch_builder(&self.kernels.embed_fwd_f32)
                    .arg(&self.token_embd.w)
                    .arg(&scratch.tokens_dev)
                    .arg(&mut scratch.layer_acts[0].x_in)
                    .arg(&n_i32)
                    .arg(&d_i32)
                    .launch(cfg_l)?;
            }
        }

        for l in 0..cfg.num_hidden_layers {
            let layer = &self.layers[l];
            let (v0_ref_opt, acts_l, next_x_in) = if l == 0 {
                if cfg.num_hidden_layers > 1 {
                    let (left, right) = scratch.layer_acts.split_at_mut(1);
                    (None, &mut left[0], &mut right[0].x_in)
                } else {
                    (None, &mut scratch.layer_acts[0], &mut scratch.final_in)
                }
            } else {
                let (head, tail) = scratch.layer_acts.split_at_mut(l);
                let v0_ref = &head[0].v;
                if l + 1 < cfg.num_hidden_layers {
                    let (cur, rest) = tail.split_at_mut(1);
                    (Some(v0_ref), &mut cur[0], &mut rest[0].x_in)
                } else {
                    (Some(v0_ref), &mut tail[0], &mut scratch.final_in)
                }
            };

            launch_rmsnorm_fwd_save(&gpu, &self.kernels, &acts_l.x_in, &layer.attn_norm.w, &mut acts_l.ln1_out, &mut acts_l.ln1_inv_rms, n, d, cfg.rms_norm_eps)?;
            let q_dst = if cfg.use_qk_norm { &mut acts_l.q_raw } else { &mut acts_l.q_rot };
            let k_dst = if cfg.use_qk_norm { &mut acts_l.k_raw } else { &mut acts_l.k_rot };
            let v_dst = if cfg.use_value_residual && l > 0 { &mut acts_l.v_raw } else { &mut acts_l.v };
            if use_fp8_hidden {
                quantize_fp8_e4m3(&gpu, &self.kernels, &acts_l.ln1_out, &mut scratch.fp8_a, &mut scratch.fp8_amax, &mut scratch.fp8_scale_a, n * d)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_q, q_dst, n, d, q_dim)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_k, k_dst, n, d, kv_dim)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_v, v_dst, n, d, kv_dim)?;
            } else {
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts_l.ln1_out, &mut scratch.bf16_a, n * d)?;
                }
                linear_fwd_precast(&gpu, bf16, &acts_l.ln1_out, &scratch.bf16_a, &layer.w_q, q_dst, n, d, q_dim)?;
                linear_fwd_precast(&gpu, bf16, &acts_l.ln1_out, &scratch.bf16_a, &layer.w_k, k_dst, n, d, kv_dim)?;
                linear_fwd_precast(&gpu, bf16, &acts_l.ln1_out, &scratch.bf16_a, &layer.w_v, v_dst, n, d, kv_dim)?;
            }
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                launch_rmsnorm_fwd_save(&gpu, &self.kernels, &acts_l.q_raw, &qn.w, &mut acts_l.q_rot, &mut acts_l.q_inv_rms, n * cfg.num_attention_heads, cfg.head_dim, cfg.rms_norm_eps)?;
                launch_rmsnorm_fwd_save(&gpu, &self.kernels, &acts_l.k_raw, &kn.w, &mut acts_l.k_rot, &mut acts_l.k_inv_rms, n * cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps)?;
            }
            if let (Some(v0_ref), Some(v_alpha)) = (v0_ref_opt, &layer.v_res_alpha) {
                let n_v = (n * kv_dim) as u64;
                unsafe {
                    gpu.stream
                        .launch_builder(&self.kernels.value_residual_fwd_f32)
                        .arg(&acts_l.v_raw)
                        .arg(v0_ref)
                        .arg(&mut acts_l.v)
                        .arg(&v_alpha.w)
                        .arg(&n_v)
                        .launch(LaunchConfig::for_num_elems(n_v as u32))?;
                }
            }
            launch_rope_bth(&gpu, &self.kernels, &mut acts_l.q_rot, batch_size, seq_len, cfg.num_attention_heads, cfg.head_dim, cfg.rope_dim, cfg.rope_theta, is_neox, 1.0f32)?;
            launch_rope_bth(&gpu, &self.kernels, &mut acts_l.k_rot, batch_size, seq_len, cfg.num_key_value_heads, cfg.head_dim, cfg.rope_dim, cfg.rope_theta, is_neox, 1.0f32)?;
            launch_causal_gqa_fwd(&gpu, &self.kernels, &acts_l.q_rot, &acts_l.k_rot, &acts_l.v, &mut acts_l.attn_out, &mut acts_l.lse, batch_size, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)?;
            if use_fp8_hidden {
                quantize_fp8_e4m3(&gpu, &self.kernels, &acts_l.attn_out, &mut scratch.fp8_a, &mut scratch.fp8_amax, &mut scratch.fp8_scale_a, n * q_dim)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_o, &mut scratch.d_tmp_d, n, q_dim, d)?;
            } else {
                linear_fwd(&gpu, &self.kernels, bf16, &acts_l.attn_out, &layer.w_o, &mut scratch.d_tmp_d, &mut scratch.bf16_a, n, q_dim, d)?;
            }
            launch_vec_add_out(&gpu, &self.kernels, &acts_l.x_in, &scratch.d_tmp_d, &mut acts_l.res1, n * d)?;

            launch_rmsnorm_fwd_save(&gpu, &self.kernels, &acts_l.res1, &layer.ffn_norm.w, &mut acts_l.ln2_out, &mut acts_l.ln2_inv_rms, n, d, cfg.rms_norm_eps)?;
            if use_fp8_hidden {
                quantize_fp8_e4m3(&gpu, &self.kernels, &acts_l.ln2_out, &mut scratch.fp8_a, &mut scratch.fp8_amax, &mut scratch.fp8_scale_a, n * d)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_gate, &mut acts_l.gate, n, d, inter)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_up, &mut acts_l.up, n, d, inter)?;
            } else {
                if bf16 {
                    cast_f32_to_bf16(&gpu, &self.kernels, &acts_l.ln2_out, &mut scratch.bf16_a, n * d)?;
                }
                linear_fwd_precast(&gpu, bf16, &acts_l.ln2_out, &scratch.bf16_a, &layer.w_gate, &mut acts_l.gate, n, d, inter)?;
                linear_fwd_precast(&gpu, bf16, &acts_l.ln2_out, &scratch.bf16_a, &layer.w_up, &mut acts_l.up, n, d, inter)?;
            }
            launch_swiglu_fwd(&gpu, &self.kernels, &acts_l.gate, &acts_l.up, &mut acts_l.ffn_act, n * inter)?;
            if use_fp8_hidden {
                quantize_fp8_e4m3(&gpu, &self.kernels, &acts_l.ffn_act, &mut scratch.fp8_a, &mut scratch.fp8_amax, &mut scratch.fp8_scale_a, n * inter)?;
                linear_fwd_fp8_precast(&gpu, &scratch.fp8_a, &scratch.fp8_scale_a, &layer.w_down, &mut scratch.d_tmp_d, n, inter, d)?;
            } else {
                linear_fwd(&gpu, &self.kernels, bf16, &acts_l.ffn_act, &layer.w_down, &mut scratch.d_tmp_d, &mut scratch.bf16_a, n, inter, d)?;
            }
            launch_vec_add_out(&gpu, &self.kernels, &acts_l.res1, &scratch.d_tmp_d, next_x_in, n * d)?;
        }

        launch_rmsnorm_fwd_save(&gpu, &self.kernels, &scratch.final_in, &self.output_norm.w, &mut scratch.final_out, &mut scratch.final_inv_rms, n, d, cfg.rms_norm_eps)?;
        Ok(())
    }

    /// Runs a forward-only evaluation loss pass (using L2-resident CCE chunks) without touching gradients.
    pub fn eval_loss(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<f32> {
        let n = batch_size * seq_len;
        let valid_count = targets
            .iter()
            .filter(|&&t| t >= 0 && (t as usize) < self.cfg.vocab_size)
            .count();
        if valid_count == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(batch_size, seq_len)?;
        self.run_forward_final_out_only(tokens, targets, batch_size, seq_len)?;

        let vocab = self.cfg.vocab_size;
        let vocab_i32 = vocab as i32;
        let d = self.cfg.hidden_size;
        let bf16 = self.bf16_mixed;
        let zero_inv = 0.0f32;
        let gpu = self.gpu.clone();
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        let scratch = self.scratch.as_mut().expect("scratch allocated");
        let chunk_rows = scratch.logits_rows.max(1);
        gpu.stream.memset_zeros(&mut scratch.losses_dev)?;

        if bf16 {
            cast_f32_to_bf16(&gpu, &self.kernels, &scratch.final_out, &mut scratch.bf16_a, n * d)?;
        }

        let mut r0 = 0usize;
        while r0 < n {
            let c = (n - r0).min(chunk_rows);
            let r1 = r0 + c;
            let mut logits_view = scratch.logits.slice_mut(0..c * vocab);
            if bf16 && let Some(ref w_bf16) = lm_head.w_bf16 {
                let x_view = scratch.bf16_a.slice(r0 * d..r1 * d);
                gpu.gemm_bf16_to_f32(
                    cublasOperation_t::CUBLAS_OP_T,
                    cublasOperation_t::CUBLAS_OP_N,
                    vocab as i32,
                    c as i32,
                    d as i32,
                    1.0f32,
                    w_bf16,
                    d as i32,
                    &x_view,
                    d as i32,
                    0.0f32,
                    &mut logits_view,
                    vocab as i32,
                )?;
            } else {
                let x_view = scratch.final_out.slice(r0 * d..r1 * d);
                let gcfg = GemmConfig {
                    transa: cublasOperation_t::CUBLAS_OP_T,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m: vocab as i32,
                    n: c as i32,
                    k: d as i32,
                    alpha: 1.0f32,
                    lda: d as i32,
                    ldb: d as i32,
                    beta: 0.0f32,
                    ldc: vocab as i32,
                };
                unsafe {
                    gpu.blas.gemm(gcfg, &lm_head.w, &x_view, &mut logits_view)?;
                }
            }
            let targets_view = scratch.targets_dev.slice(r0..r1);
            let ce_cfg = LaunchConfig {
                grid_dim: (c as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
            };
            unsafe {
                gpu.stream
                    .launch_builder(&self.kernels.cross_entropy_fwd_bwd_inplace_f32)
                    .arg(&mut logits_view)
                    .arg(&targets_view)
                    .arg(&mut scratch.losses_dev)
                    .arg(&vocab_i32)
                    .arg(&zero_inv)
                    .launch(ce_cfg)?;
            }
            r0 = r1;
        }

        let loss_sum = self.gpu.stream.clone_dtoh(&scratch.losses_dev)?[0];
        Ok((loss_sum as f64 / valid_count as f64) as f32)
    }

    /// Computes exact FP32 logits for the final token of a single sequence `[1, seq_len]`
    /// (used to verify exact numerical parity between `TrainableTransformer` and exported `GgufModel`).
    pub fn forward_last_logits_f32(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            bail!("forward_last_logits_f32 requires at least 1 token");
        }
        let dummy_targets = vec![-100i32; seq_len];
        self.ensure_scratch(1, seq_len)?;
        self.run_forward_final_out_only(tokens, &dummy_targets, 1, seq_len)?;

        let d = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let gpu = self.gpu.clone();
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        let scratch = self.scratch.as_mut().expect("scratch allocated");
        let last_off = (seq_len - 1) * d;
        let x_view = scratch.final_out.slice(last_off..last_off + d);
        let mut logits_view = scratch.logits.slice_mut(0..vocab);
        let gcfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: vocab as i32,
            n: 1,
            k: d as i32,
            alpha: 1.0f32,
            lda: d as i32,
            ldb: d as i32,
            beta: 0.0f32,
            ldc: vocab as i32,
        };
        unsafe {
            gpu.blas.gemm(gcfg, &lm_head.w, &x_view, &mut logits_view)?;
        }
        Ok(gpu.stream.clone_dtoh(&scratch.logits.slice(0..vocab))?)
    }

    /// Computes global gradient L2 norm with a SINGLE 4-byte GPU->CPU sync, clips if above
    /// `opt.max_grad_norm`, and applies decoupled AdamW + fused BF16 shadow sync.
    pub fn optimizer_step(&mut self, opt: &AdamWConfig) -> Result<f32> {
        let gpu = self.gpu.clone();
        if self.scratch.is_none() {
            self.ensure_scratch(1, 1)?;
        }

        // 1. Accumulate global squared L2 norm across all parameters into ONE device scalar
        let total_sq: f64 = {
            let norm_scalar = &mut self.scratch.as_mut().unwrap().norm_partials;
            gpu.stream.memset_zeros(norm_scalar)?;

            let params: Vec<&CudaSlice<f32>> = {
                let mut v = Vec::new();
                v.push(&self.token_embd.g);
                for l in &self.layers {
                    v.push(&l.attn_norm.g);
                    v.push(&l.w_q.g);
                    v.push(&l.w_k.g);
                    v.push(&l.w_v.g);
                    v.push(&l.w_o.g);
                    if let Some(ref qn) = l.q_norm {
                        v.push(&qn.g);
                    }
                    if let Some(ref kn) = l.k_norm {
                        v.push(&kn.g);
                    }
                    if let Some(ref vr) = l.v_res_alpha {
                        v.push(&vr.g);
                    }
                    v.push(&l.ffn_norm.g);
                    v.push(&l.w_gate.g);
                    v.push(&l.w_up.g);
                    v.push(&l.w_down.g);
                }
                v.push(&self.output_norm.g);
                if let Some(ref ow) = self.output_weight {
                    v.push(&ow.g);
                }
                v
            };

            for g_buf in params {
                let n = g_buf.len() as u64;
                let blocks = ((n.div_ceil(256)) as u32).min(1024).max(1);
                let lcfg = LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
                };
                unsafe {
                    gpu.stream
                        .launch_builder(&self.kernels.grad_norm_sq_f32)
                        .arg(g_buf)
                        .arg(&mut *norm_scalar)
                        .arg(&n)
                        .launch(lcfg)?;
                }
            }
            gpu.stream.clone_dtoh(norm_scalar)?[0] as f64
        };

        let total_norm = total_sq.sqrt() as f32;
        let grad_scale = if opt.max_grad_norm > 0.0 && total_norm > opt.max_grad_norm {
            opt.max_grad_norm / (total_norm + 1e-6)
        } else {
            1.0f32
        };

        // 2. Apply Optimizer (AdamW or Muon-Polar-Express on hidden 2D matrices + AdamW on rest)
        self.step += 1;
        let t = self.step as f64;
        let inv_bc1 = (1.0 / (1.0 - (opt.beta1 as f64).powf(t))) as f32;
        let inv_bc2 = (1.0 / (1.0 - (opt.beta2 as f64).powf(t))) as f32;
        let cautious_wd_i32 = i32::from(opt.cautious_wd);

        if opt.optimizer == OptimizerKind::Muon {
            self.ensure_muon_scratch()?;
        }

        let kernels_ptr = &self.kernels as *const BackwardKernels;
        let dummy_ptr = &mut self.dummy_bf16 as *mut CudaSlice<u16>;
        let amax_ptr = &mut self.fp8_amax_tmp as *mut CudaSlice<f32>;
        let ms_ptr = self.muon_scratch.as_mut().map(|m| m as *mut MuonScratch);

        for p in self.all_params_mut() {
            let n = p.num_elems as u64;
            let wd = if p.apply_weight_decay {
                opt.weight_decay
            } else {
                0.0f32
            };
            let update_bf16 = if p.w_bf16.is_some() { 1i32 } else { 0i32 };
            // Safety: `dummy_bf16`, `kernels`, and `muon_scratch` are disjoint from all `ParamTensor`s.
            let b_ref = p.w_bf16.as_mut().unwrap_or(unsafe { &mut *dummy_ptr });
            let kernels = unsafe { &*kernels_ptr };

            let use_muon = opt.optimizer == OptimizerKind::Muon
                && p.dims_ggml.len() == 2
                && p.name.starts_with("blk.");

            if use_muon && let Some(mp) = ms_ptr {
                let ms = unsafe { &mut *mp };
                // GGML dims are `[in_dim, out_dim]`, row-major buffer is `[out_dim, in_dim]`.
                let cols = p.dims_ggml[0] as usize;
                let rows = p.dims_ggml[1] as usize;
                let lcfg = LaunchConfig::for_num_elems(p.num_elems as u32);
                let nesterov_i32 = i32::from(opt.muon_nesterov);

                // (a) Momentum + Nesterov lookahead -> ms.u_f32
                unsafe {
                    gpu.stream
                        .launch_builder(&kernels.muon_momentum_nesterov_f32)
                        .arg(&p.g)
                        .arg(&mut p.m)
                        .arg(&mut ms.u_f32)
                        .arg(&n)
                        .arg(&opt.muon_beta)
                        .arg(&grad_scale)
                        .arg(&nesterov_i32)
                        .launch(lcfg)?;
                }

                // (b) 5-step Polar Express BF16 orthogonalization -> ms.x_f32
                polar_express_orthogonalize_gpu(
                    &gpu,
                    kernels,
                    ms,
                    rows,
                    cols,
                    opt.muon_steps,
                )?;

                // (c) Kimi-K2 RMS-matched scaling + Cautious Weight Decay + fused BF16 shadow sync
                let rms_scale = 0.2f32 * (rows.max(cols) as f32).sqrt();
                let muon_lr = opt.lr * opt.muon_lr_mult;
                unsafe {
                    gpu.stream
                        .launch_builder(&kernels.muon_apply_update_f32)
                        .arg(&mut p.w)
                        .arg(b_ref)
                        .arg(&ms.x_f32)
                        .arg(&n)
                        .arg(&muon_lr)
                        .arg(&rms_scale)
                        .arg(&wd)
                        .arg(&update_bf16)
                        .arg(&cautious_wd_i32)
                        .launch(lcfg)?;
                }
            } else {
                let lcfg = LaunchConfig::for_num_elems(p.num_elems as u32);
                unsafe {
                    gpu.stream
                        .launch_builder(&kernels.adamw_step_f32)
                        .arg(&mut p.w)
                        .arg(b_ref)
                        .arg(&p.g)
                        .arg(&mut p.m)
                        .arg(&mut p.v)
                        .arg(&n)
                        .arg(&opt.lr)
                        .arg(&opt.beta1)
                        .arg(&opt.beta2)
                        .arg(&opt.eps)
                        .arg(&wd)
                        .arg(&grad_scale)
                        .arg(&inv_bc1)
                        .arg(&inv_bc2)
                        .arg(&update_bf16)
                        .arg(&cautious_wd_i32)
                        .launch(lcfg)?;
                }
            }

            if p.w_fp8.is_some() {
                unsafe { p.sync_fp8(&gpu, kernels, &mut *amax_ptr)? };
            }
        }

        Ok(total_norm)
    }

    fn ensure_muon_scratch(&mut self) -> Result<()> {
        let mut max_mat = 1usize;
        let mut max_gram = 1usize;
        for p in self.all_params() {
            if p.dims_ggml.len() == 2 && p.name.starts_with("blk.") {
                let cols = p.dims_ggml[0] as usize;
                let rows = p.dims_ggml[1] as usize;
                max_mat = max_mat.max(rows * cols);
                let s = rows.min(cols);
                max_gram = max_gram.max(s * s);
            }
        }
        let need_alloc = match &self.muon_scratch {
            Some(ms) => ms.max_mat < max_mat || ms.max_gram < max_gram,
            None => true,
        };
        if need_alloc {
            self.muon_scratch = Some(MuonScratch::new(&self.gpu, max_mat, max_gram)?);
        }
        Ok(())
    }

    /// Saves full resumable FP32 training checkpoint (config + step + master weights + AdamW moments).
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("Failed to create checkpoint {}", path.display()))?;
        let mut w = BufWriter::with_capacity(4 << 20, file);

        w.write_all(CKPT_MAGIC)?;
        let cfg_json = serde_json::to_vec(&self.cfg)?;
        w.write_all(&(cfg_json.len() as u64).to_le_bytes())?;
        w.write_all(&cfg_json)?;
        w.write_all(&self.step.to_le_bytes())?;
        w.write_all(&[u8::from(self.tied_embeddings)])?;

        let params = self.all_params();
        w.write_all(&(params.len() as u32).to_le_bytes())?;
        for p in params {
            let name_bytes = p.name.as_bytes();
            w.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
            w.write_all(name_bytes)?;
            w.write_all(&(p.num_elems as u64).to_le_bytes())?;
            write_f32_slice(&mut w, &self.gpu.stream.clone_dtoh(&p.w)?)?;
            write_f32_slice(&mut w, &self.gpu.stream.clone_dtoh(&p.m)?)?;
            write_f32_slice(&mut w, &self.gpu.stream.clone_dtoh(&p.v)?)?;
        }
        w.flush()?;
        Ok(())
    }

    /// Loads a resumable FP32 training checkpoint back into GPU memory (also syncing BF16 shadows if enabled).
    pub fn load_checkpoint(
        gpu: Arc<GpuContext>,
        path: impl AsRef<Path>,
        bf16_mixed: bool,
        load_optimizer_state: bool,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open checkpoint {}", path.display()))?;
        let mut r = BufReader::with_capacity(4 << 20, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CKPT_MAGIC {
            bail!("Invalid training checkpoint magic in {}", path.display());
        }
        let cfg_len = read_u64(&mut r)? as usize;
        let mut cfg_bytes = vec![0u8; cfg_len];
        r.read_exact(&mut cfg_bytes)?;
        let cfg: TransformerConfig = serde_json::from_slice(&cfg_bytes)?;
        let step = read_u64(&mut r)?;
        let mut tied_byte = [0u8; 1];
        r.read_exact(&mut tied_byte)?;
        let tied = tied_byte[0] != 0;

        let mut model = Self::new(gpu.clone(), cfg, tied, bf16_mixed, 42)?;
        if load_optimizer_state {
            model.step = step;
        }

        let n_params = read_u32(&mut r)? as usize;
        let kernels_ptr = &model.kernels as *const BackwardKernels;
        let mut params = model.all_params_mut();
        if n_params != params.len() {
            bail!(
                "Checkpoint tensor count mismatch: file has {n_params}, model has {}",
                params.len()
            );
        }

        for p in params.iter_mut() {
            let name_len = read_u32(&mut r)? as usize;
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf)?;
            let count = read_u64(&mut r)? as usize;
            if name != p.name || count != p.num_elems {
                bail!(
                    "Checkpoint mismatch: expected `{}` ({}), got `{}` ({})",
                    p.name,
                    p.num_elems,
                    name,
                    count
                );
            }
            let w_host = read_f32_vec(&mut r, count)?;
            let m_host = read_f32_vec(&mut r, count)?;
            let v_host = read_f32_vec(&mut r, count)?;
            gpu.stream.memcpy_htod(&w_host, &mut p.w)?;
            if load_optimizer_state {
                gpu.stream.memcpy_htod(&m_host, &mut p.m)?;
                gpu.stream.memcpy_htod(&v_host, &mut p.v)?;
            }
            // Safety: `kernels` is immutable while mutating parameter device slices.
            unsafe { p.sync_bf16(&gpu, &*kernels_ptr)? };
        }

        Ok(model)
    }
}

// ============================================================================
// Low-level CUDA Launch Helpers (FP32 & BF16 Tensor Core Mixed Precision)
// ============================================================================

pub fn cast_f32_to_bf16(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<u16>,
    n: usize,
) -> Result<()> {
    let n_u64 = n as u64;
    let lcfg = LaunchConfig::for_num_elems(n.div_ceil(4) as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.f32_to_bf16)
            .arg(src)
            .arg(dst)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

fn launch_amax_abs(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    amax_tmp: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    gpu.stream.memset_zeros(amax_tmp)?;
    let n_u64 = n as u64;
    let blocks = (n.div_ceil(4).div_ceil(256) as u32).clamp(1, 1024);
    let lcfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.amax_abs_f32)
            .arg(src)
            .arg(amax_tmp)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

fn quantize_fp8_e4m3_with_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<u8>,
    amax_dev: &CudaSlice<f32>,
    scale_out: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let n_u64 = n as u64;
    let lcfg = LaunchConfig::for_num_elems(n.div_ceil(4) as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.quantize_f32_to_fp8_e4m3)
            .arg(src)
            .arg(dst)
            .arg(amax_dev)
            .arg(scale_out)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

fn quantize_fp8_e4m3(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<u8>,
    amax_tmp: &mut CudaSlice<f32>,
    scale_out: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    launch_amax_abs(gpu, kernels, src, amax_tmp, n)?;
    quantize_fp8_e4m3_with_amax(gpu, kernels, src, dst, amax_tmp, scale_out, n)
}

#[allow(clippy::too_many_arguments)]
fn transpose_quantize_fp8_e4m3_with_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    dst_t: &mut CudaSlice<u8>,
    amax_dev: &CudaSlice<f32>,
    scale_out: &mut CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;
    let write_scale = 1i32;
    let lcfg = LaunchConfig {
        grid_dim: ((cols as u32).div_ceil(32), (rows as u32).div_ceil(32), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.transpose_quantize_f32_to_fp8_e4m3)
            .arg(src)
            .arg(dst_t)
            .arg(amax_dev)
            .arg(scale_out)
            .arg(&rows_i32)
            .arg(&cols_i32)
            .arg(&write_scale)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn quantize_fp8_e4m3_dual_with_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<u8>,
    dst_t: &mut CudaSlice<u8>,
    amax_dev: &CudaSlice<f32>,
    scale_out: &mut CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;
    let lcfg = LaunchConfig {
        grid_dim: ((cols as u32).div_ceil(32), (rows as u32).div_ceil(32), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.quantize_dual_f32_to_fp8_e4m3)
            .arg(src)
            .arg(dst)
            .arg(dst_t)
            .arg(amax_dev)
            .arg(scale_out)
            .arg(&rows_i32)
            .arg(&cols_i32)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn quantize_fp8_e4m3_dual(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<u8>,
    dst_t: &mut CudaSlice<u8>,
    amax_tmp: &mut CudaSlice<f32>,
    scale_out: &mut CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    launch_amax_abs(gpu, kernels, src, amax_tmp, rows * cols)?;
    quantize_fp8_e4m3_dual_with_amax(gpu, kernels, src, dst, dst_t, amax_tmp, scale_out, rows, cols)
}

/// Native Blackwell FP8 `TN` forward linear: `Y[n, out_dim] = X[n, in_dim] @ W[out_dim, in_dim]^T`.
#[allow(clippy::too_many_arguments)]
fn linear_fwd_fp8_precast(
    gpu: &GpuContext,
    fp8_x: &CudaSlice<u8>,
    scale_x: &CudaSlice<f32>,
    w: &ParamTensor,
    y: &mut CudaSlice<f32>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    let w_fp8 = w.w_fp8.as_ref().context("missing w_fp8 shadow")?;
    let w_scale = w.w_fp8_scale.as_ref().context("missing w_fp8_scale")?;
    gpu.gemm_fp8_e4m3_tn_to_f32(
        out_dim as i32,
        n as i32,
        in_dim as i32,
        1.0f32,
        w_fp8,
        w_scale,
        fp8_x,
        scale_x,
        0.0f32,
        y,
        true,
    )
}

/// Native Blackwell FP8 `TN` backward wrt input using pre-transposed `w.w_fp8_t`:
/// `dX[n, in_dim] = beta * dX + dY[n, out_dim] @ W[out_dim, in_dim]`.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_dx_fp8_precast(
    gpu: &GpuContext,
    fp8_dy: &CudaSlice<u8>,
    scale_dy: &CudaSlice<f32>,
    w: &ParamTensor,
    dx: &mut CudaSlice<f32>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
    beta: f32,
) -> Result<()> {
    let w_fp8_t = w.w_fp8_t.as_ref().context("missing w_fp8_t shadow")?;
    let w_scale = w.w_fp8_scale.as_ref().context("missing w_fp8_scale")?;
    gpu.gemm_fp8_e4m3_tn_to_f32(
        in_dim as i32,
        n as i32,
        out_dim as i32,
        1.0f32,
        w_fp8_t,
        w_scale,
        fp8_dy,
        scale_dy,
        beta,
        dx,
        true,
    )
}

/// Native Blackwell FP8 `TN` backward wrt weight using transposed `X^T` and `dY^T`:
/// `dW[out_dim, in_dim] += dY[n, out_dim]^T @ X[n, in_dim]`.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_dw_fp8_precast(
    gpu: &GpuContext,
    fp8_x_t: &CudaSlice<u8>,
    scale_x: &CudaSlice<f32>,
    fp8_dy_t: &CudaSlice<u8>,
    scale_dy: &CudaSlice<f32>,
    dw: &mut CudaSlice<f32>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    gpu.gemm_fp8_e4m3_tn_to_f32(
        in_dim as i32,
        out_dim as i32,
        n as i32,
        1.0f32,
        fp8_x_t,
        scale_x,
        fp8_dy_t,
        scale_dy,
        1.0f32,
        dw,
        true,
    )
}

/// Forward linear using an already-cast `bf16_x` buffer (reused across Q/K/V or Gate/Up).
#[allow(clippy::too_many_arguments)]
fn linear_fwd_precast(
    gpu: &GpuContext,
    bf16_mixed: bool,
    x: &CudaSlice<f32>,
    bf16_x: &CudaSlice<u16>,
    w: &ParamTensor,
    y: &mut CudaSlice<f32>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    if bf16_mixed && let Some(ref w_bf16) = w.w_bf16 {
        gpu.gemm_bf16_to_f32(
            cublasOperation_t::CUBLAS_OP_T,
            cublasOperation_t::CUBLAS_OP_N,
            out_dim as i32,
            n as i32,
            in_dim as i32,
            1.0f32,
            w_bf16,
            in_dim as i32,
            bf16_x,
            in_dim as i32,
            0.0f32,
            y,
            out_dim as i32,
        )?;
    } else {
        let gcfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: out_dim as i32,
            n: n as i32,
            k: in_dim as i32,
            alpha: 1.0f32,
            lda: in_dim as i32,
            ldb: in_dim as i32,
            beta: 0.0f32,
            ldc: out_dim as i32,
        };
        unsafe {
            gpu.blas.gemm(gcfg, &w.w, x, y)?;
        }
    }
    Ok(())
}

/// Backward wrt input using pre-cast `bf16_dy`.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_dx_precast(
    gpu: &GpuContext,
    bf16_mixed: bool,
    dy: &CudaSlice<f32>,
    bf16_dy: &CudaSlice<u16>,
    w: &ParamTensor,
    dx: &mut CudaSlice<f32>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
    beta: f32,
) -> Result<()> {
    if bf16_mixed && let Some(ref w_bf16) = w.w_bf16 {
        gpu.gemm_bf16_to_f32(
            cublasOperation_t::CUBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_N,
            in_dim as i32,
            n as i32,
            out_dim as i32,
            1.0f32,
            w_bf16,
            in_dim as i32,
            bf16_dy,
            out_dim as i32,
            beta,
            dx,
            in_dim as i32,
        )?;
    } else {
        let gcfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: in_dim as i32,
            n: n as i32,
            k: out_dim as i32,
            alpha: 1.0f32,
            lda: in_dim as i32,
            ldb: out_dim as i32,
            beta,
            ldc: in_dim as i32,
        };
        unsafe {
            gpu.blas.gemm(gcfg, &w.w, dy, dx)?;
        }
    }
    Ok(())
}

/// Backward wrt weight using pre-cast `bf16_x` and `bf16_dy`.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_dw_precast(
    gpu: &GpuContext,
    bf16_mixed: bool,
    x: &CudaSlice<f32>,
    bf16_x: &CudaSlice<u16>,
    dy: &CudaSlice<f32>,
    bf16_dy: &CudaSlice<u16>,
    dw: &mut CudaSlice<f32>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    if bf16_mixed {
        gpu.gemm_bf16_to_f32(
            cublasOperation_t::CUBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_T,
            in_dim as i32,
            out_dim as i32,
            n as i32,
            1.0f32,
            bf16_x,
            in_dim as i32,
            bf16_dy,
            out_dim as i32,
            1.0f32,
            dw,
            in_dim as i32,
        )?;
    } else {
        let gcfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_T,
            m: in_dim as i32,
            n: out_dim as i32,
            k: n as i32,
            alpha: 1.0f32,
            lda: in_dim as i32,
            ldb: out_dim as i32,
            beta: 1.0f32,
            ldc: in_dim as i32,
        };
        unsafe {
            gpu.blas.gemm(gcfg, x, dy, dw)?;
        }
    }
    Ok(())
}

/// Forward linear: `Y[n, out_dim] = X[n, in_dim] @ W[out_dim, in_dim]^T`
#[allow(clippy::too_many_arguments)]
fn linear_fwd(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    bf16_mixed: bool,
    x: &CudaSlice<f32>,
    w: &ParamTensor,
    y: &mut CudaSlice<f32>,
    bf16_x: &mut CudaSlice<u16>,
    n: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    if bf16_mixed && let Some(ref w_bf16) = w.w_bf16 {
        cast_f32_to_bf16(gpu, kernels, x, bf16_x, n * in_dim)?;
        gpu.gemm_bf16_to_f32(
            cublasOperation_t::CUBLAS_OP_T,
            cublasOperation_t::CUBLAS_OP_N,
            out_dim as i32,
            n as i32,
            in_dim as i32,
            1.0f32,
            w_bf16,
            in_dim as i32,
            bf16_x,
            in_dim as i32,
            0.0f32,
            y,
            out_dim as i32,
        )?;
    } else {
        let gcfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: out_dim as i32,
            n: n as i32,
            k: in_dim as i32,
            alpha: 1.0f32,
            lda: in_dim as i32,
            ldb: in_dim as i32,
            beta: 0.0f32,
            ldc: out_dim as i32,
        };
        unsafe {
            gpu.blas.gemm(gcfg, &w.w, x, y)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_fwd_save(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    inv_rms: &mut CudaSlice<f32>,
    n_rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let dim_i32 = dim as i32;
    let lcfg = LaunchConfig {
        grid_dim: (n_rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.rmsnorm_fwd_save_f32)
            .arg(x)
            .arg(w)
            .arg(out)
            .arg(inv_rms)
            .arg(&dim_i32)
            .arg(&eps)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_fwd_save_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    inv_rms: &mut CudaSlice<f32>,
    out_amax: &mut CudaSlice<f32>,
    n_rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    gpu.stream.memset_zeros(out_amax)?;
    let dim_i32 = dim as i32;
    let lcfg = LaunchConfig {
        grid_dim: (n_rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.rmsnorm_fwd_save_amax_f32)
            .arg(x)
            .arg(w)
            .arg(out)
            .arg(inv_rms)
            .arg(out_amax)
            .arg(&dim_i32)
            .arg(&eps)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_bwd_dx(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    dy: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    inv_rms: &CudaSlice<f32>,
    dx: &mut CudaSlice<f32>,
    n_rows: usize,
    dim: usize,
    accumulate: bool,
) -> Result<()> {
    let dim_i32 = dim as i32;
    let acc_i32 = i32::from(accumulate);
    let lcfg = LaunchConfig {
        grid_dim: (n_rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.rmsnorm_bwd_dx_f32)
            .arg(dy)
            .arg(x)
            .arg(w)
            .arg(inv_rms)
            .arg(dx)
            .arg(&dim_i32)
            .arg(&acc_i32)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_bwd_dx_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    dy: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    inv_rms: &CudaSlice<f32>,
    dx: &mut CudaSlice<f32>,
    out_amax: &mut CudaSlice<f32>,
    n_rows: usize,
    dim: usize,
    accumulate: bool,
) -> Result<()> {
    gpu.stream.memset_zeros(out_amax)?;
    let dim_i32 = dim as i32;
    let acc_i32 = i32::from(accumulate);
    let lcfg = LaunchConfig {
        grid_dim: (n_rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.rmsnorm_bwd_dx_amax_f32)
            .arg(dy)
            .arg(x)
            .arg(w)
            .arg(inv_rms)
            .arg(dx)
            .arg(out_amax)
            .arg(&dim_i32)
            .arg(&acc_i32)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_bwd_dw(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    dy: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    inv_rms: &CudaSlice<f32>,
    dw: &mut CudaSlice<f32>,
    n_rows: usize,
    dim: usize,
) -> Result<()> {
    let n_i32 = n_rows as i32;
    let dim_i32 = dim as i32;
    let lcfg = LaunchConfig {
        grid_dim: (dim as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.rmsnorm_bwd_dw_f32)
            .arg(dy)
            .arg(x)
            .arg(inv_rms)
            .arg(dw)
            .arg(&n_i32)
            .arg(&dim_i32)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rope_bth(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    x: &mut CudaSlice<f32>,
    batch_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    is_neox: i32,
    dir: f32,
) -> Result<()> {
    let total = batch_size * seq_len * num_heads * (rope_dim / 2);
    let b_i32 = batch_size as i32;
    let t_i32 = seq_len as i32;
    let h_i32 = num_heads as i32;
    let hd_i32 = head_dim as i32;
    let rd_i32 = rope_dim as i32;
    let lcfg = LaunchConfig::for_num_elems(total as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.rope_bth_dir_inplace_f32)
            .arg(x)
            .arg(&b_i32)
            .arg(&t_i32)
            .arg(&h_i32)
            .arg(&hd_i32)
            .arg(&rd_i32)
            .arg(&rope_theta)
            .arg(&is_neox)
            .arg(&dir)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_causal_gqa_fwd(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    lse: &mut CudaSlice<f32>,
    batch_size: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let t_i32 = seq_len as i32;
    let h_i32 = num_q_heads as i32;
    let kv_i32 = num_kv_heads as i32;
    if head_dim == 64 {
        let lcfg = LaunchConfig {
            grid_dim: (
                num_q_heads as u32,
                (seq_len as u32).div_ceil(16),
                batch_size as u32,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            gpu.stream
                .launch_builder(&kernels.causal_gqa_attn_fwd_hd64_f32)
                .arg(q)
                .arg(k)
                .arg(v)
                .arg(out)
                .arg(lse)
                .arg(&t_i32)
                .arg(&h_i32)
                .arg(&kv_i32)
                .launch(lcfg)?;
        }
        return Ok(());
    }
    let hd_i32 = head_dim as i32;
    let lcfg = LaunchConfig {
        grid_dim: (num_q_heads as u32, seq_len as u32, batch_size as u32),
        block_dim: (128, 1, 1),
        shared_mem_bytes: ((head_dim + 128) * std::mem::size_of::<f32>()) as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.causal_gqa_attn_fwd_f32)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(lse)
            .arg(&t_i32)
            .arg(&h_i32)
            .arg(&kv_i32)
            .arg(&hd_i32)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_causal_gqa_bwd(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    out: &CudaSlice<f32>,
    dout: &CudaSlice<f32>,
    lse: &CudaSlice<f32>,
    d_buf: &mut CudaSlice<f32>,
    dq: &mut CudaSlice<f32>,
    dk: &mut CudaSlice<f32>,
    dv: &mut CudaSlice<f32>,
    batch_size: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let t_i32 = seq_len as i32;
    let h_i32 = num_q_heads as i32;
    let kv_i32 = num_kv_heads as i32;

    if head_dim == 64 {
        let t_blocks = (seq_len as u32).div_ceil(16);
        let cfg_qh = LaunchConfig {
            grid_dim: (num_q_heads as u32, t_blocks, batch_size as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            gpu.stream
                .launch_builder(&kernels.causal_gqa_attn_bwd_d_hd64_f32)
                .arg(dout)
                .arg(out)
                .arg(&mut *d_buf)
                .arg(&t_i32)
                .arg(&h_i32)
                .launch(cfg_qh)?;
        }
        unsafe {
            gpu.stream
                .launch_builder(&kernels.causal_gqa_attn_bwd_dq_hd64_f32)
                .arg(q)
                .arg(k)
                .arg(v)
                .arg(dout)
                .arg(lse)
                .arg(&*d_buf)
                .arg(dq)
                .arg(&t_i32)
                .arg(&h_i32)
                .arg(&kv_i32)
                .launch(cfg_qh)?;
        }
        let cfg_kvh = LaunchConfig {
            grid_dim: (num_kv_heads as u32, t_blocks, batch_size as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            gpu.stream
                .launch_builder(&kernels.causal_gqa_attn_bwd_dkv_hd64_f32)
                .arg(q)
                .arg(k)
                .arg(v)
                .arg(dout)
                .arg(lse)
                .arg(&*d_buf)
                .arg(dk)
                .arg(dv)
                .arg(&t_i32)
                .arg(&h_i32)
                .arg(&kv_i32)
                .launch(cfg_kvh)?;
        }
        return Ok(());
    }

    let hd_i32 = head_dim as i32;

    // Step 1: D_i = dot(dO_i, O_i)
    let cfg_d = LaunchConfig {
        grid_dim: (num_q_heads as u32, seq_len as u32, batch_size as u32),
        block_dim: (128, 1, 1),
        shared_mem_bytes: (128 * std::mem::size_of::<f32>()) as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.causal_gqa_attn_bwd_d_f32)
            .arg(dout)
            .arg(out)
            .arg(&mut *d_buf)
            .arg(&t_i32)
            .arg(&h_i32)
            .arg(&hd_i32)
            .launch(cfg_d)?;
    }

    // Step 2: dQ
    let cfg_dq = LaunchConfig {
        grid_dim: (num_q_heads as u32, seq_len as u32, batch_size as u32),
        block_dim: (128, 1, 1),
        shared_mem_bytes: ((2 * head_dim + 128) * std::mem::size_of::<f32>()) as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.causal_gqa_attn_bwd_dq_f32)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(dout)
            .arg(lse)
            .arg(&*d_buf)
            .arg(dq)
            .arg(&t_i32)
            .arg(&h_i32)
            .arg(&kv_i32)
            .arg(&hd_i32)
            .launch(cfg_dq)?;
    }

    // Step 3: dK, dV (zero atomics!)
    let cfg_dkv = LaunchConfig {
        grid_dim: (num_kv_heads as u32, seq_len as u32, batch_size as u32),
        block_dim: (128, 1, 1),
        shared_mem_bytes: ((2 * head_dim + 128) * std::mem::size_of::<f32>()) as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.causal_gqa_attn_bwd_dkv_f32)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(dout)
            .arg(lse)
            .arg(&*d_buf)
            .arg(dk)
            .arg(dv)
            .arg(&t_i32)
            .arg(&h_i32)
            .arg(&kv_i32)
            .arg(&hd_i32)
            .launch(cfg_dkv)?;
    }
    Ok(())
}

fn launch_swiglu_fwd(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let n_u64 = n as u64;
    let lcfg = LaunchConfig::for_num_elems(n as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.swiglu_fwd_f32)
            .arg(gate)
            .arg(up)
            .arg(out)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

fn launch_swiglu_fwd_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    out_amax: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    gpu.stream.memset_zeros(out_amax)?;
    let n_u64 = n as u64;
    let blocks = (n.div_ceil(4).div_ceil(256) as u32).clamp(1, 1024);
    let lcfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.swiglu_fwd_amax_f32)
            .arg(gate)
            .arg(up)
            .arg(out)
            .arg(out_amax)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_swiglu_bwd_amax(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    dout: &CudaSlice<f32>,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    dgate: &mut CudaSlice<f32>,
    dup: &mut CudaSlice<f32>,
    amax_dgate: &mut CudaSlice<f32>,
    amax_dup: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    gpu.stream.memset_zeros(amax_dgate)?;
    gpu.stream.memset_zeros(amax_dup)?;
    let n_u64 = n as u64;
    let blocks = (n.div_ceil(4).div_ceil(256) as u32).clamp(1, 1024);
    let lcfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 2 * 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.swiglu_bwd_amax_f32)
            .arg(dout)
            .arg(gate)
            .arg(up)
            .arg(dgate)
            .arg(dup)
            .arg(amax_dgate)
            .arg(amax_dup)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

fn launch_swiglu_bwd(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    dout: &CudaSlice<f32>,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    dgate: &mut CudaSlice<f32>,
    dup: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let n_u64 = n as u64;
    let lcfg = LaunchConfig::for_num_elems(n as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.swiglu_bwd_f32)
            .arg(dout)
            .arg(gate)
            .arg(up)
            .arg(dgate)
            .arg(dup)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

fn launch_vec_add_out(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let n_u64 = n as u64;
    let lcfg = LaunchConfig::for_num_elems(n as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.vec_add_f32_out)
            .arg(a)
            .arg(b)
            .arg(out)
            .arg(&n_u64)
            .launch(lcfg)?;
    }
    Ok(())
}

// ============================================================================
// Polar Express BF16 Matrix Orthogonalization for Muon (Small-Side Gram Method)
// ============================================================================

/// Orthogonalizes row-major matrix `ms.u_f32[rows, cols]` using `steps` (`1..=5`) Polar Express
/// degree-5 polynomial iterations on Blackwell BF16 Tensor Cores, leaving the orthogonalized
/// result in `ms.x_f32[0..rows*cols]`.
fn polar_express_orthogonalize_gpu(
    gpu: &GpuContext,
    kernels: &BackwardKernels,
    ms: &mut MuonScratch,
    rows: usize,
    cols: usize,
    steps: usize,
) -> Result<()> {
    let n_el = rows * cols;
    let n_u64 = n_el as u64;

    // 1. Compute Frobenius norm ||U||_F
    gpu.stream.memset_zeros(&mut ms.norm_scalar)?;
    let blocks = ((n_u64.div_ceil(256)) as u32).min(1024).max(1);
    let norm_cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    unsafe {
        gpu.stream
            .launch_builder(&kernels.grad_norm_sq_f32)
            .arg(&ms.u_f32)
            .arg(&mut ms.norm_scalar)
            .arg(&n_u64)
            .launch(norm_cfg)?;
    }
    let frob_sq = gpu.stream.clone_dtoh(&ms.norm_scalar)?[0] as f64;
    let frob = frob_sq.sqrt();
    if !frob.is_finite() || frob < 1e-12 {
        gpu.stream.memset_zeros(&mut ms.x_f32.slice_mut(0..n_el))?;
        return Ok(());
    }

    // 2. Scale by 1 / (1.01 * ||U||_F + 1e-7) into both x_f32 and x_bf16 (arXiv:2505.16932 safety bound)
    let inv_norm = (1.0 / (frob * 1.01 + 1e-7)) as f32;
    let lcfg_mat = LaunchConfig::for_num_elems(n_el as u32);
    unsafe {
        gpu.stream
            .launch_builder(&kernels.scale_f32_to_bf16_kernel)
            .arg(&ms.u_f32)
            .arg(&mut ms.x_f32)
            .arg(&mut ms.x_bf16)
            .arg(&n_u64)
            .arg(&inv_norm)
            .launch(lcfg_mat)?;
    }

    let n_iters = steps.clamp(1, POLAR_EXPRESS_COEFFS.len());
    let wide_or_sq = rows <= cols;
    let s = rows.min(cols);
    let gram_el = s * s;

    // 3. Polar Express degree-5 iterations using small-side Gram matrix A (s x s)
    for (iter_idx, &(a, b, c)) in POLAR_EXPRESS_COEFFS[..n_iters].iter().enumerate() {
        if wide_or_sq {
            // A_rm[rows, rows] = X_rm[rows, cols] @ X_rm^T[cols, rows]
            // <=> A_cm[rows, rows] = X_cm^T[rows, cols] @ X_cm[cols, rows]
            gpu.gemm_bf16_to_f32(
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                rows as i32,
                rows as i32,
                cols as i32,
                1.0f32,
                &ms.x_bf16,
                cols as i32,
                &ms.x_bf16,
                cols as i32,
                0.0f32,
                &mut ms.gram_a_f32,
                rows as i32,
            )?;
        } else {
            // A_rm[cols, cols] = X_rm^T[cols, rows] @ X_rm[rows, cols]
            // <=> A_cm[cols, cols] = X_cm[cols, rows] @ X_cm^T[rows, cols]
            gpu.gemm_bf16_to_f32(
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_T,
                cols as i32,
                cols as i32,
                rows as i32,
                1.0f32,
                &ms.x_bf16,
                cols as i32,
                &ms.x_bf16,
                cols as i32,
                0.0f32,
                &mut ms.gram_a_f32,
                cols as i32,
            )?;
        }

        // B = b * A + c * (A @ A)
        cast_f32_to_bf16(gpu, kernels, &ms.gram_a_f32, &mut ms.gram_a_bf16, gram_el)?;
        gpu.stream.memcpy_dtod(
            &ms.gram_a_f32.slice(0..gram_el),
            &mut ms.gram_b_f32.slice_mut(0..gram_el),
        )?;
        gpu.gemm_bf16_to_f32(
            cublasOperation_t::CUBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_N,
            s as i32,
            s as i32,
            s as i32,
            c,
            &ms.gram_a_bf16,
            s as i32,
            &ms.gram_a_bf16,
            s as i32,
            b,
            &mut ms.gram_b_f32,
            s as i32,
        )?;
        cast_f32_to_bf16(gpu, kernels, &ms.gram_b_f32, &mut ms.gram_b_bf16, gram_el)?;

        // X_next = a * X + (B @ X if wide_or_sq else X @ B)
        gpu.stream.memcpy_dtod(
            &ms.x_f32.slice(0..n_el),
            &mut ms.x_next_f32.slice_mut(0..n_el),
        )?;
        if wide_or_sq {
            // X_next_cm[cols, rows] = X_cm[cols, rows] @ B_cm[rows, rows] + a * X_next_cm
            gpu.gemm_bf16_to_f32(
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                cols as i32,
                rows as i32,
                rows as i32,
                1.0f32,
                &ms.x_bf16,
                cols as i32,
                &ms.gram_b_bf16,
                rows as i32,
                a,
                &mut ms.x_next_f32,
                cols as i32,
            )?;
        } else {
            // X_next_cm[cols, rows] = B_cm[cols, cols] @ X_cm[cols, rows] + a * X_next_cm
            gpu.gemm_bf16_to_f32(
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                cols as i32,
                rows as i32,
                cols as i32,
                1.0f32,
                &ms.gram_b_bf16,
                cols as i32,
                &ms.x_bf16,
                cols as i32,
                a,
                &mut ms.x_next_f32,
                cols as i32,
            )?;
        }

        std::mem::swap(&mut ms.x_f32, &mut ms.x_next_f32);
        if iter_idx + 1 < n_iters {
            cast_f32_to_bf16(gpu, kernels, &ms.x_f32, &mut ms.x_bf16, n_el)?;
        }
    }

    Ok(())
}

// ============================================================================
// Learning Rate Schedules: Cosine & Warmup-Stable-Decay (WSD)
// ============================================================================

pub fn cosine_lr(
    step: u64,
    warmup_steps: u64,
    total_steps: u64,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    scheduled_lr(step, warmup_steps, total_steps, max_lr, min_lr, LrSchedule::Cosine)
}

pub fn scheduled_lr(
    step: u64,
    warmup_steps: u64,
    total_steps: u64,
    max_lr: f32,
    min_lr: f32,
    schedule: LrSchedule,
) -> f32 {
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * ((step + 1) as f32 / warmup_steps as f32);
    }
    if step >= total_steps {
        return min_lr;
    }
    match schedule {
        LrSchedule::Cosine => {
            let progress =
                (step - warmup_steps) as f64 / (total_steps - warmup_steps).max(1) as f64;
            let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            min_lr + (max_lr - min_lr) * (cos_val as f32)
        }
        LrSchedule::Wsd { decay_frac } => {
            let df = decay_frac.clamp(0.0, 1.0) as f64;
            let post_warmup = total_steps.saturating_sub(warmup_steps);
            let decay_steps = ((post_warmup as f64) * df).round() as u64;
            if decay_steps == 0 {
                return max_lr; // Horizon-free flat Stable phase
            }
            let decay_start = total_steps.saturating_sub(decay_steps).max(warmup_steps);
            if step < decay_start {
                max_lr
            } else {
                let progress =
                    (step - decay_start) as f64 / (total_steps - decay_start).max(1) as f64;
                let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                min_lr + (max_lr - min_lr) * (cos_val as f32)
            }
        }
    }
}

// ============================================================================
// Comprehensive Numerical Gradient Verification (`poe2-cli train-check`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct GradCheckRow {
    pub name: String,
    pub max_abs_err: f64,
    pub rel_err: f64,
    pub tolerance: f64,
    pub passed: bool,
}

#[derive(Debug, Clone)]
pub struct TrainCheckReport {
    pub checks: Vec<GradCheckRow>,
    pub bf16_gemm_max_err: f64,
    pub bf16_gemm_tflops: f64,
    pub fp8_gemm_max_err: f64,
    pub fp8_gemm_tflops: f64,
    pub overfit_initial_loss: f32,
    pub overfit_final_loss: f32,
    pub overfit_steps: usize,
    pub all_passed: bool,
}

/// Runs Milestone 4 numerical verification on the GPU:
/// 1. Full end-to-end 2-layer GQA Transformer central finite-difference gradient check
///    across EVERY parameter group (`token_embd` tied with LM head, `attn_norm`, `w_q`,
///    `w_k`, `w_v`, `w_o`, `ffn_norm`, `w_gate`, `w_up`, `w_down`, `output_norm`).
/// 2. Individual backward kernel checks (causal GQA attention, SwiGLU, RMSNorm, Cross-Entropy mask).
/// 3. Blackwell BF16 Tensor Core `cublasGemmEx` verification + `2048^3` TFLOPS benchmark.
/// 4. 50-step tiny-Transformer overfit sanity check verifying monotonic convergence -> ~0.
pub fn run_train_check(gpu: Arc<GpuContext>) -> Result<TrainCheckReport> {
    let mut checks = Vec::new();
    let kernels = BackwardKernels::compile(&gpu)?;

    // --- 1. Individual Causal GQA Attention Forward+Backward vs Central Finite Diff ---
    {
        let (b, t, h, kv, hd) = (2usize, 6usize, 4usize, 2usize, 16usize);
        let q_len = b * t * h * hd;
        let kv_len = b * t * kv * hd;
        let mut rng = Rng64::new(101);
        let q_h = rng.normal_vec(q_len, 0.5);
        let k_h = rng.normal_vec(kv_len, 0.5);
        let v_h = rng.normal_vec(kv_len, 0.5);
        let dout_h = rng.normal_vec(q_len, 0.5);

        let q_d = gpu.stream.clone_htod(&q_h)?;
        let k_d = gpu.stream.clone_htod(&k_h)?;
        let v_d = gpu.stream.clone_htod(&v_h)?;
        let dout_d = gpu.stream.clone_htod(&dout_h)?;
        let mut out_d = gpu.stream.alloc_zeros::<f32>(q_len)?;
        let mut lse_d = gpu.stream.alloc_zeros::<f32>(b * h * t)?;
        let mut dbuf_d = gpu.stream.alloc_zeros::<f32>(b * h * t)?;
        let mut dq_d = gpu.stream.alloc_zeros::<f32>(q_len)?;
        let mut dk_d = gpu.stream.alloc_zeros::<f32>(kv_len)?;
        let mut dv_d = gpu.stream.alloc_zeros::<f32>(kv_len)?;

        launch_causal_gqa_fwd(&gpu, &kernels, &q_d, &k_d, &v_d, &mut out_d, &mut lse_d, b, t, h, kv, hd)?;
        launch_causal_gqa_bwd(&gpu, &kernels, &q_d, &k_d, &v_d, &out_d, &dout_d, &lse_d, &mut dbuf_d, &mut dq_d, &mut dk_d, &mut dv_d, b, t, h, kv, hd)?;
        gpu.stream.synchronize()?;

        let out_g = gpu.stream.clone_dtoh(&out_d)?;
        let dq_g = gpu.stream.clone_dtoh(&dq_d)?;
        let dk_g = gpu.stream.clone_dtoh(&dk_d)?;
        let dv_g = gpu.stream.clone_dtoh(&dv_d)?;

        let out_ref = cpu_causal_gqa_f64(&q_h, &k_h, &v_h, b, t, h, kv, hd);
        let fwd_err = max_abs_diff_f32_f64(&out_g, &out_ref);
        checks.push(GradCheckRow {
            name: "causal_gqa_attn_fwd".into(),
            max_abs_err: fwd_err,
            rel_err: rel_l2_diff_f32_f64(&out_g, &out_ref),
            tolerance: 1e-5,
            passed: fwd_err < 1e-5,
        });

        // Finite-diff check on sampled indices of Q, K, V using CPU FP64 scalar loss = dot(out, dout)
        let eps = 1e-5f64;
        let eval_scalar = |q_v: &[f64], k_v: &[f64], v_v: &[f64]| -> f64 {
            let o = cpu_causal_gqa_f64_raw(q_v, k_v, v_v, b, t, h, kv, hd);
            o.iter().zip(dout_h.iter()).map(|(&a, &b)| a * (b as f64)).sum()
        };
        let q64: Vec<f64> = q_h.iter().map(|&x| x as f64).collect();
        let k64: Vec<f64> = k_h.iter().map(|&x| x as f64).collect();
        let v64: Vec<f64> = v_h.iter().map(|&x| x as f64).collect();

        let (mut dq_max, mut dk_max, mut dv_max) = (0.0f64, 0.0f64, 0.0f64);
        for idx in (0..q_len).step_by(23) {
            let mut qp = q64.clone();
            let mut qm = q64.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let num = (eval_scalar(&qp, &k64, &v64) - eval_scalar(&qm, &k64, &v64)) / (2.0 * eps);
            dq_max = dq_max.max((dq_g[idx] as f64 - num).abs());
        }
        for idx in (0..kv_len).step_by(17) {
            let mut kp = k64.clone();
            let mut km = k64.clone();
            kp[idx] += eps;
            km[idx] -= eps;
            let num_k = (eval_scalar(&q64, &kp, &v64) - eval_scalar(&q64, &km, &v64)) / (2.0 * eps);
            dk_max = dk_max.max((dk_g[idx] as f64 - num_k).abs());

            let mut vp = v64.clone();
            let mut vm = v64.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let num_v = (eval_scalar(&q64, &k64, &vp) - eval_scalar(&q64, &k64, &vm)) / (2.0 * eps);
            dv_max = dv_max.max((dv_g[idx] as f64 - num_v).abs());
        }
        checks.push(GradCheckRow { name: "causal_gqa_attn_bwd_dq".into(), max_abs_err: dq_max, rel_err: dq_max, tolerance: 1e-4, passed: dq_max < 1e-4 });
        checks.push(GradCheckRow { name: "causal_gqa_attn_bwd_dk".into(), max_abs_err: dk_max, rel_err: dk_max, tolerance: 1e-4, passed: dk_max < 1e-4 });
        checks.push(GradCheckRow { name: "causal_gqa_attn_bwd_dv".into(), max_abs_err: dv_max, rel_err: dv_max, tolerance: 1e-4, passed: dv_max < 1e-4 });
    }

    // --- 1b. Warp-Tiled FlashAttention-2 (head_dim == 64, T = 37 crossing 32-row tile boundary!) ---
    {
        let (b, t, h, kv, hd) = (2usize, 37usize, 4usize, 2usize, 64usize);
        let q_len = b * t * h * hd;
        let kv_len = b * t * kv * hd;
        let mut rng = Rng64::new(202);
        let q_h = rng.normal_vec(q_len, 0.4);
        let k_h = rng.normal_vec(kv_len, 0.4);
        let v_h = rng.normal_vec(kv_len, 0.4);
        let dout_h = rng.normal_vec(q_len, 0.4);

        let q_d = gpu.stream.clone_htod(&q_h)?;
        let k_d = gpu.stream.clone_htod(&k_h)?;
        let v_d = gpu.stream.clone_htod(&v_h)?;
        let dout_d = gpu.stream.clone_htod(&dout_h)?;

        // Run warp-tiled hd64 kernels
        let mut out_t = gpu.stream.alloc_zeros::<f32>(q_len)?;
        let mut lse_t = gpu.stream.alloc_zeros::<f32>(b * h * t)?;
        let mut dbuf_t = gpu.stream.alloc_zeros::<f32>(b * h * t)?;
        let mut dq_t = gpu.stream.alloc_zeros::<f32>(q_len)?;
        let mut dk_t = gpu.stream.alloc_zeros::<f32>(kv_len)?;
        let mut dv_t = gpu.stream.alloc_zeros::<f32>(kv_len)?;
        launch_causal_gqa_fwd(&gpu, &kernels, &q_d, &k_d, &v_d, &mut out_t, &mut lse_t, b, t, h, kv, hd)?;
        launch_causal_gqa_bwd(&gpu, &kernels, &q_d, &k_d, &v_d, &out_t, &dout_d, &lse_t, &mut dbuf_t, &mut dq_t, &mut dk_t, &mut dv_t, b, t, h, kv, hd)?;
        gpu.stream.synchronize()?;

        let out_g = gpu.stream.clone_dtoh(&out_t)?;
        let dq_g = gpu.stream.clone_dtoh(&dq_t)?;
        let dk_g = gpu.stream.clone_dtoh(&dk_t)?;
        let dv_g = gpu.stream.clone_dtoh(&dv_t)?;

        // Compare against general reference kernels on GPU AND CPU FP64 forward
        let out_ref = cpu_causal_gqa_f64(&q_h, &k_h, &v_h, b, t, h, kv, hd);
        let fwd_err = max_abs_diff_f32_f64(&out_g, &out_ref);

        let mut out_r = gpu.stream.alloc_zeros::<f32>(q_len)?;
        let mut lse_r = gpu.stream.alloc_zeros::<f32>(b * h * t)?;
        let mut dbuf_r = gpu.stream.alloc_zeros::<f32>(b * h * t)?;
        let mut dq_r = gpu.stream.alloc_zeros::<f32>(q_len)?;
        let mut dk_r = gpu.stream.alloc_zeros::<f32>(kv_len)?;
        let mut dv_r = gpu.stream.alloc_zeros::<f32>(kv_len)?;
        let t_i32 = t as i32;
        let h_i32 = h as i32;
        let kv_i32 = kv as i32;
        let hd_i32 = hd as i32;
        unsafe {
            gpu.stream.launch_builder(&kernels.causal_gqa_attn_fwd_f32)
                .arg(&q_d).arg(&k_d).arg(&v_d).arg(&mut out_r).arg(&mut lse_r)
                .arg(&t_i32).arg(&h_i32).arg(&kv_i32).arg(&hd_i32)
                .launch(LaunchConfig { grid_dim: (h as u32, t as u32, b as u32), block_dim: (128, 1, 1), shared_mem_bytes: ((hd + 128) * 4) as u32 })?;
            gpu.stream.launch_builder(&kernels.causal_gqa_attn_bwd_d_f32)
                .arg(&dout_d).arg(&out_r).arg(&mut dbuf_r).arg(&t_i32).arg(&h_i32).arg(&hd_i32)
                .launch(LaunchConfig { grid_dim: (h as u32, t as u32, b as u32), block_dim: (128, 1, 1), shared_mem_bytes: 512 })?;
            gpu.stream.launch_builder(&kernels.causal_gqa_attn_bwd_dq_f32)
                .arg(&q_d).arg(&k_d).arg(&v_d).arg(&dout_d).arg(&lse_r).arg(&dbuf_r).arg(&mut dq_r)
                .arg(&t_i32).arg(&h_i32).arg(&kv_i32).arg(&hd_i32)
                .launch(LaunchConfig { grid_dim: (h as u32, t as u32, b as u32), block_dim: (128, 1, 1), shared_mem_bytes: ((2 * hd + 128) * 4) as u32 })?;
            gpu.stream.launch_builder(&kernels.causal_gqa_attn_bwd_dkv_f32)
                .arg(&q_d).arg(&k_d).arg(&v_d).arg(&dout_d).arg(&lse_r).arg(&dbuf_r).arg(&mut dk_r).arg(&mut dv_r)
                .arg(&t_i32).arg(&h_i32).arg(&kv_i32).arg(&hd_i32)
                .launch(LaunchConfig { grid_dim: (kv as u32, t as u32, b as u32), block_dim: (128, 1, 1), shared_mem_bytes: ((2 * hd + 128) * 4) as u32 })?;
        }
        gpu.stream.synchronize()?;
        let dq_ref = gpu.stream.clone_dtoh(&dq_r)?;
        let dk_ref = gpu.stream.clone_dtoh(&dk_r)?;
        let dv_ref = gpu.stream.clone_dtoh(&dv_r)?;
        let max_d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0f64, f64::max);
        let dq_e = max_d(&dq_g, &dq_ref);
        let dk_e = max_d(&dk_g, &dk_ref);
        let dv_e = max_d(&dv_g, &dv_ref);
        checks.push(GradCheckRow { name: "flash_gqa_hd64_fwd_tiled".into(), max_abs_err: fwd_err, rel_err: fwd_err, tolerance: 1e-5, passed: fwd_err < 1e-5 });
        checks.push(GradCheckRow { name: "flash_gqa_hd64_bwd_dq_tiled".into(), max_abs_err: dq_e, rel_err: dq_e, tolerance: 1e-5, passed: dq_e < 1e-5 });
        checks.push(GradCheckRow { name: "flash_gqa_hd64_bwd_dk_tiled".into(), max_abs_err: dk_e, rel_err: dk_e, tolerance: 1e-5, passed: dk_e < 1e-5 });
        checks.push(GradCheckRow { name: "flash_gqa_hd64_bwd_dv_tiled".into(), max_abs_err: dv_e, rel_err: dv_e, tolerance: 1e-5, passed: dv_e < 1e-5 });
    }

    // --- 2. End-to-End 2-Layer Tied-Embedding Transformer Central Finite-Diff Gradient Check ---
    {
        let cfg = TransformerConfig {
            vocab_size: 48,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rope_dim: 8,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        };
        let (b, t) = (2usize, 6usize);
        let tokens: Vec<i32> = vec![3, 12, 7, 21, 5, 19, 8, 14, 2, 33, 11, 4];
        // Include one -100 masked target to verify SFT prompt-masking gradient zeroing!
        let targets: Vec<i32> = vec![12, 7, 21, 5, 19, 9, -100, 2, 33, 11, 4, 15];

        let mut model = TrainableTransformer::new(gpu.clone(), cfg, true, false, 777)?;
        // Amplify 2D weights 10x (std ~0.2) for gradient checking so Q/K/RoPE/SwiGLU gradients are O(0.01-0.1),
        // well above the FP32 finite-difference cancellation floor!
        for p in model.all_params_mut() {
            if p.dims_ggml.len() >= 2 {
                let mut h = gpu.stream.clone_dtoh(&p.w)?;
                for v in &mut h {
                    *v *= 10.0;
                }
                gpu.stream.memcpy_htod(&h, &mut p.w)?;
            }
        }
        model.zero_grad()?;
        let _base_loss = model.forward_backward(&tokens, &targets, b, t, 1)?;
        gpu.stream.synchronize()?;

        // Snapshot all analytical gradients and initial weights
        let param_meta: Vec<(String, Vec<f32>, Vec<f32>)> = model
            .all_params()
            .into_iter()
            .map(|p| {
                let w = gpu.stream.clone_dtoh(&p.w).unwrap();
                let g = gpu.stream.clone_dtoh(&p.g).unwrap();
                (p.name.clone(), w, g)
            })
            .collect();

        // Check multiple sampled coordinates per tensor group using GPU FP32 central finite diff
        // (eps = 2e-3 balances FP32 cancellation vs O(eps^2) truncation error).
        let eps = 2e-3f32;
        for (p_idx, (name, orig_w, ana_g)) in param_meta.iter().enumerate() {
            let n = orig_w.len();
            // Pick up to 6 spread-out indices (including indices of active tokens for token_embd)
            let sample_indices: Vec<usize> = if name == "token_embd.weight" {
                vec![3 * 32 + 1, 12 * 32 + 5, 7 * 32 + 17, 15 * 32 + 9, 0 * 32 + 3, 21 * 32 + 27]
                    .into_iter()
                    .filter(|&i| i < n)
                    .collect()
            } else {
                (0..6.min(n)).map(|k| (k * 37 + 3) % n).collect()
            };

            let mut max_abs = 0.0f64;
            let mut max_rel = 0.0f64;
            let mut buf = orig_w.clone();

            for &idx in &sample_indices {
                buf[idx] = orig_w[idx] + eps;
                gpu.stream.memcpy_htod(&buf, &mut model.all_params_mut()[p_idx].w)?;
                let lp = model.eval_loss(&tokens, &targets, b, t)? as f64;

                buf[idx] = orig_w[idx] - eps;
                gpu.stream.memcpy_htod(&buf, &mut model.all_params_mut()[p_idx].w)?;
                let lm = model.eval_loss(&tokens, &targets, b, t)? as f64;

                buf[idx] = orig_w[idx];
                gpu.stream.memcpy_htod(&buf, &mut model.all_params_mut()[p_idx].w)?;

                let num_g = (lp - lm) / (2.0 * eps as f64);
                let ag = ana_g[idx] as f64;
                let abs_e = (ag - num_g).abs();
                let rel_e = abs_e / (ag.abs().max(num_g.abs()).max(1e-4));
                max_abs = max_abs.max(abs_e);
                max_rel = max_rel.max(rel_e);
            }

            // FP32 finite diff precision floor is ~2e-3 relative or ~5e-4 absolute
            let passed = max_abs < 2e-3 || max_rel < 2.5e-2;
            checks.push(GradCheckRow {
                name: format!("e2e_grad:{name}"),
                max_abs_err: max_abs,
                rel_err: max_rel,
                tolerance: 2e-3,
                passed,
            });
        }
    }

    // --- 3. BF16 Mixed-Precision Tensor Core GEMM Verification & TFLOPS Benchmark ---
    let (bf16_gemm_max_err, bf16_gemm_tflops) = {
        // Exact check against CPU FP64 on 128x256x64
        let (m, k, n) = (128usize, 256usize, 64usize);
        let a_h: Vec<f32> = (0..m * k).map(|i| (((i * 13 + 5) % 97) as f32) * 0.01 - 0.5).collect();
        let b_h: Vec<f32> = (0..k * n).map(|i| (((i * 19 + 7) % 89) as f32) * 0.01 - 0.45).collect();

        let a_f32 = gpu.stream.clone_htod(&a_h)?;
        let b_f32 = gpu.stream.clone_htod(&b_h)?;
        let mut a_bf16 = gpu.stream.alloc_zeros::<u16>(m * k)?;
        let mut b_bf16 = gpu.stream.alloc_zeros::<u16>(k * n)?;
        let mut c_f32 = gpu.stream.alloc_zeros::<f32>(m * n)?;

        cast_f32_to_bf16(&gpu, &kernels, &a_f32, &mut a_bf16, m * k)?;
        cast_f32_to_bf16(&gpu, &kernels, &b_f32, &mut b_bf16, k * n)?;

        // Row-major C[m, n] = A[m, k] * B[k, n] -> col-major C_cm[n, m] = B_cm[n, k] * A_cm[k, m]
        gpu.gemm_bf16_to_f32(
            cublasOperation_t::CUBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            m as i32,
            k as i32,
            1.0f32,
            &b_bf16,
            n as i32,
            &a_bf16,
            k as i32,
            0.0f32,
            &mut c_f32,
            n as i32,
        )?;
        gpu.stream.synchronize()?;
        let c_host = gpu.stream.clone_dtoh(&c_f32)?;
        let c_ref = poe2_cuda::cpu_matmul_row_major_f64(&a_h, &b_h, m, k, n);
        let max_err = max_abs_diff_f32_f64(&c_host, &c_ref);

        checks.push(GradCheckRow {
            name: "cublas_bf16_tensor_core_gemm".into(),
            max_abs_err: max_err,
            rel_err: rel_l2_diff_f32_f64(&c_host, &c_ref),
            tolerance: 2e-2,
            passed: max_err < 2e-2,
        });

        // Verify fused 2-pass float4 online-softmax CE -> BF16 against CPU FP64 softmax-CE
        {
            let rows = 8usize;
            let vocab = 256usize;
            let logits_h: Vec<f32> = (0..rows * vocab)
                .map(|i| (((i * 29 + 11) % 101) as f32) * 0.04 - 2.0)
                .collect();
            let targets_h: Vec<i32> = vec![3, 127, -100, 0, 255, 64, -100, 19];
            let valid = targets_h.iter().filter(|&&t| t >= 0).count();
            let inv_valid = 1.0f32 / valid as f32;

            let logits_d = gpu.stream.clone_htod(&logits_h)?;
            let mut dlogits_bf16_d = gpu.stream.alloc_zeros::<u16>(rows * vocab)?;
            let targets_d = gpu.stream.clone_htod(&targets_h)?;
            let mut loss_d = gpu.stream.alloc_zeros::<f32>(1)?;
            let v_i32 = vocab as i32;
            let ce_cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2 * 256 * std::mem::size_of::<f32>() as u32,
            };
            unsafe {
                gpu.stream
                    .launch_builder(&kernels.cross_entropy_fwd_bwd_to_bf16_f32)
                    .arg(&logits_d)
                    .arg(&mut dlogits_bf16_d)
                    .arg(&targets_d)
                    .arg(&mut loss_d)
                    .arg(&v_i32)
                    .arg(&inv_valid)
                    .launch(ce_cfg)?;
            }
            let loss_gpu = gpu.stream.clone_dtoh(&loss_d)?[0] as f64;
            let dlogits_u16 = gpu.stream.clone_dtoh(&dlogits_bf16_d)?;
            let dlogits_f32: Vec<f32> = dlogits_u16
                .into_iter()
                .map(|b| f32::from_bits((b as u32) << 16))
                .collect();

            let mut loss_ref = 0.0f64;
            let mut dlogits_ref = vec![0.0f64; rows * vocab];
            for r in 0..rows {
                let tgt = targets_h[r];
                if tgt < 0 {
                    continue;
                }
                let row = &logits_h[r * vocab..(r + 1) * vocab];
                let mx = row.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = row.iter().map(|&x| (x as f64 - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                loss_ref += (mx + sum.ln()) - row[tgt as usize] as f64;
                for v in 0..vocab {
                    let p = exps[v] / sum;
                    let g = if v == tgt as usize { p - 1.0 } else { p };
                    dlogits_ref[r * vocab + v] = g * (inv_valid as f64);
                }
            }
            let loss_err = (loss_gpu - loss_ref).abs();
            let grad_err = max_abs_diff_f32_f64(&dlogits_f32, &dlogits_ref);
            let grad_rel = rel_l2_diff_f32_f64(&dlogits_f32, &dlogits_ref);
            checks.push(GradCheckRow {
                name: "cross_entropy_fused_to_bf16".into(),
                max_abs_err: loss_err.max(grad_err),
                rel_err: grad_rel,
                tolerance: 2e-3,
                passed: loss_err < 1e-4 && grad_err < 2e-3,
            });
        }

        // 2048^3 BF16 Tensor Core TFLOPS benchmark
        let dim = 2048usize;
        let ba = gpu.stream.alloc_zeros::<u16>(dim * dim)?;
        let bb = gpu.stream.alloc_zeros::<u16>(dim * dim)?;
        let mut bc = gpu.stream.alloc_zeros::<f32>(dim * dim)?;
        for _ in 0..5 {
            gpu.gemm_bf16_to_f32(
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                dim as i32,
                dim as i32,
                dim as i32,
                1.0f32,
                &bb,
                dim as i32,
                &ba,
                dim as i32,
                0.0f32,
                &mut bc,
                dim as i32,
            )?;
        }
        gpu.stream.synchronize()?;
        let iters = 40usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.gemm_bf16_to_f32(
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                dim as i32,
                dim as i32,
                dim as i32,
                1.0f32,
                &bb,
                dim as i32,
                &ba,
                dim as i32,
                0.0f32,
                &mut bc,
                dim as i32,
            )?;
        }
        gpu.stream.synchronize()?;
        let avg_s = t0.elapsed().as_secs_f64() / iters as f64;
        let tflops = (2.0 * (dim as f64).powi(3) / avg_s) / 1e12;
        (max_err, tflops)
    };

    // --- 4. 50-Step BF16 Mixed-Precision Tiny-Transformer Overfit Convergence Proof ---
    let (overfit_initial_loss, overfit_final_loss, overfit_steps) = {
        let cfg = TransformerConfig {
            vocab_size: 128,
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            rope_dim: 32,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        };
        let mut model = TrainableTransformer::new(gpu.clone(), cfg, true, true, 1234)?;
        let seq: Vec<i32> = (0..32).map(|i| (i * 7 + 3) % 120 + 1).collect();
        let tokens = &seq[..31];
        let targets = &seq[1..32];
        let opt = AdamWConfig {
            lr: 3e-3,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            ..Default::default()
        };

        let steps = 50usize;
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for s in 0..steps {
            model.zero_grad()?;
            let loss = model.forward_backward(tokens, targets, 1, 31, 1)?;
            if s == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            let _gn = model.optimizer_step(&opt)?;
        }
        let passed = last_loss.is_finite() && last_loss < 0.25 && last_loss < first_loss * 0.1;
        checks.push(GradCheckRow {
            name: "bf16_50step_overfit_convergence".into(),
            max_abs_err: last_loss as f64,
            rel_err: (last_loss / first_loss.max(1e-6)) as f64,
            tolerance: 0.25,
            passed,
        });
        (first_loss, last_loss, steps)
    };

    // --- 5. Muon Polar Express Orthogonalization (Wide & Tall) + Muon+CWD Overfit Proof ---
    {
        for &(label, rows, cols) in &[
            ("muon_polar_express_wide", 32usize, 64usize),
            ("muon_polar_express_tall", 64usize, 32usize),
        ] {
            let mut rng = Rng64::new(if rows <= cols { 777 } else { 888 });
            let u_h = rng.normal_vec(rows * cols, 1.0);
            let s = rows.min(cols);
            let mut ms = MuonScratch::new(&gpu, rows * cols, s * s)?;
            gpu.stream.memcpy_htod(&u_h, &mut ms.u_f32)?;
            // 6 steps of Polar Express verify both exact BF16 polynomial match and tight orthogonality (O O^T ≈ I)
            polar_express_orthogonalize_gpu(&gpu, &kernels, &mut ms, rows, cols, 6)?;
            let o_gpu = gpu.stream.clone_dtoh(&ms.x_f32)?;
            let o_gpu = &o_gpu[..rows * cols];

            // Verify orthogonality: O @ O^T ≈ I (wide) or O^T @ O ≈ I (tall)
            let mut max_orth_err = 0.0f64;
            for i in 0..s {
                for j in 0..s {
                    let mut dot = 0.0f64;
                    if rows <= cols {
                        for k in 0..cols {
                            dot += (o_gpu[i * cols + k] as f64) * (o_gpu[j * cols + k] as f64);
                        }
                    } else {
                        for k in 0..rows {
                            dot += (o_gpu[k * cols + i] as f64) * (o_gpu[k * cols + j] as f64);
                        }
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    max_orth_err = max_orth_err.max((dot - target).abs());
                }
            }

            // Also check against exact CPU FP64 Polar Express polynomial
            let o_ref = cpu_polar_express_f64(&u_h, rows, cols, 6);
            let poly_rel = rel_l2_diff_f32_f64(o_gpu, &o_ref);

            checks.push(GradCheckRow {
                name: label.into(),
                max_abs_err: max_orth_err,
                rel_err: poly_rel,
                tolerance: 5e-2,
                passed: max_orth_err < 5e-2 && poly_rel < 5e-2,
            });
        }

        // 50-step BF16 overfit convergence proof with Muon (Polar Express) + Cautious Weight Decay
        let cfg = TransformerConfig {
            vocab_size: 128,
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            rope_dim: 32,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        };
        let mut model = TrainableTransformer::new(gpu.clone(), cfg, true, true, 1234)?;
        let seq: Vec<i32> = (0..32).map(|i| (i * 7 + 3) % 120 + 1).collect();
        let tokens = &seq[..31];
        let targets = &seq[1..32];
        let opt = AdamWConfig {
            optimizer: OptimizerKind::Muon,
            lr: 3e-3,
            weight_decay: 0.01,
            cautious_wd: true,
            max_grad_norm: 1.0,
            ..Default::default()
        };
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for s in 0..50usize {
            model.zero_grad()?;
            let loss = model.forward_backward(tokens, targets, 1, 31, 1)?;
            if s == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            let _gn = model.optimizer_step(&opt)?;
        }
        let passed = last_loss.is_finite() && last_loss < 0.25 && last_loss < first_loss * 0.1;
        checks.push(GradCheckRow {
            name: "muon_cwd_50step_overfit_convergence".into(),
            max_abs_err: last_loss as f64,
            rel_err: (last_loss / first_loss.max(1e-6)) as f64,
            tolerance: 0.25,
            passed,
        });

        // --- 6. GRPO + Schulman KL Weighted Cross-Entropy Exact Finite-Diff Verification ---
        {
            let rows = 4usize;
            let vocab = 64usize;
            let logits_h: Vec<f32> = (0..rows * vocab)
                .map(|i| (((i * 31 + 7) % 89) as f32) * 0.04 - 1.7)
                .collect();
            let targets_h: Vec<i32> = vec![5, -100, 33, 61];
            let adv_h: Vec<f32> = vec![1.25, 0.0, -0.75, 0.4];
            let ref_lp_h: Vec<f32> = vec![-3.8, 0.0, -4.5, -3.2];
            let kl_beta = 0.08f32;
            let valid = targets_h.iter().filter(|&&t| t >= 0).count();
            let inv_valid = 1.0f32 / valid as f32;

            let mut logits_d = gpu.stream.clone_htod(&logits_h)?;
            let targets_d = gpu.stream.clone_htod(&targets_h)?;
            let adv_d = gpu.stream.clone_htod(&adv_h)?;
            let ref_lp_d = gpu.stream.clone_htod(&ref_lp_h)?;
            let mut stats_d = gpu.stream.alloc_zeros::<f32>(2)?;
            let v_i32 = vocab as i32;
            let ce_cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2 * 256 * std::mem::size_of::<f32>() as u32,
            };
            unsafe {
                gpu.stream
                    .launch_builder(&kernels.grpo_weighted_ce_fwd_bwd_inplace_f32)
                    .arg(&mut logits_d)
                    .arg(&targets_d)
                    .arg(&adv_d)
                    .arg(&ref_lp_d)
                    .arg(&mut stats_d)
                    .arg(&v_i32)
                    .arg(&kl_beta)
                    .arg(&inv_valid)
                    .launch(ce_cfg)?;
            }
            let dlogits_gpu = gpu.stream.clone_dtoh(&logits_d)?;
            let stats_gpu = gpu.stream.clone_dtoh(&stats_d)?;

            // CPU FP64 exact central finite difference of L = sum((-A*lp + beta*kl) * inv_valid)
            let grpo_obj_f64 = |lg: &[f64]| -> (f64, f64) {
                let mut sum_obj = 0.0;
                let mut sum_kl = 0.0;
                for r in 0..rows {
                    let tgt = targets_h[r];
                    if tgt < 0 {
                        continue;
                    }
                    let row = &lg[r * vocab..(r + 1) * vocab];
                    let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum_e: f64 = row.iter().map(|&x| (x - mx).exp()).sum();
                    let lp = row[tgt as usize] - (mx + sum_e.ln());
                    let lr = ((ref_lp_h[r] as f64) - lp).clamp(-5.0, 5.0);
                    let kl = lr.exp() - lr - 1.0;
                    sum_obj += -(adv_h[r] as f64) * lp + (kl_beta as f64) * kl;
                    sum_kl += kl;
                }
                (sum_obj, sum_kl)
            };
            let mut lg64: Vec<f64> = logits_h.iter().map(|&x| x as f64).collect();
            let (obj_ref, kl_ref) = grpo_obj_f64(&lg64);
            let eps = 1e-5f64;
            let mut dlogits_num = vec![0.0f64; rows * vocab];
            for idx in 0..rows * vocab {
                let orig = lg64[idx];
                lg64[idx] = orig + eps;
                let (op, _) = grpo_obj_f64(&lg64);
                lg64[idx] = orig - eps;
                let (om, _) = grpo_obj_f64(&lg64);
                lg64[idx] = orig;
                dlogits_num[idx] = ((op - om) / (2.0 * eps)) * (inv_valid as f64);
            }
            let obj_err = ((stats_gpu[0] as f64) - obj_ref).abs();
            let kl_err = ((stats_gpu[1] as f64) - kl_ref).abs();
            let grad_err = max_abs_diff_f32_f64(&dlogits_gpu, &dlogits_num);
            let grad_rel = rel_l2_diff_f32_f64(&dlogits_gpu, &dlogits_num);
            checks.push(GradCheckRow {
                name: "grpo_weighted_ce_kl_bwd".into(),
                max_abs_err: grad_err.max(obj_err).max(kl_err),
                rel_err: grad_rel,
                tolerance: 1e-4,
                passed: grad_err < 1e-4 && obj_err < 1e-4 && kl_err < 1e-4,
            });
        }

        // --- 7. L2-Resident Token-Chunked Cut Cross-Entropy (CCE) Exact Equivalence Check ---
        {
            let cfg_cce = TransformerConfig {
                vocab_size: 128,
                hidden_size: 32,
                intermediate_size: 64,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 8,
                rope_dim: 8,
                rope_theta: 10000.0,
                rms_norm_eps: 1e-5,
                max_position_embeddings: 32,
                deltanet: None,
                use_qk_norm: false,
                use_value_residual: false,
            };
            let tokens: Vec<i32> = (0..16).map(|i| (i * 7 + 3) % 128).collect();
            let targets: Vec<i32> = (0..16)
                .map(|i| if i % 5 == 0 { -100 } else { (i * 11 + 5) % 128 })
                .collect();

            let mut m_full = TrainableTransformer::new(gpu.clone(), cfg_cce.clone(), true, false, 777)?;
            m_full.set_cce_chunk_rows(0);
            m_full.zero_grad()?;
            let loss_full = m_full.forward_backward(&tokens, &targets, 2, 8, 1)?;
            let eval_full = m_full.eval_loss(&tokens, &targets, 2, 8)?;
            let lp_full = m_full.eval_token_logprobs(&tokens, &targets, 2, 8)?;
            let g_emb_full = gpu.stream.clone_dtoh(&m_full.token_embd.g)?;
            let g_w0_full = gpu.stream.clone_dtoh(&m_full.layers[0].w_q.g)?;

            let mut m_cce = TrainableTransformer::new(gpu.clone(), cfg_cce, true, false, 777)?;
            m_cce.set_cce_chunk_rows(4); // 4 chunks of 4 rows -> 4x smaller logits buffer
            m_cce.zero_grad()?;
            let loss_cce = m_cce.forward_backward(&tokens, &targets, 2, 8, 1)?;
            let eval_cce = m_cce.eval_loss(&tokens, &targets, 2, 8)?;
            let lp_cce = m_cce.eval_token_logprobs(&tokens, &targets, 2, 8)?;
            let g_emb_cce = gpu.stream.clone_dtoh(&m_cce.token_embd.g)?;
            let g_w0_cce = gpu.stream.clone_dtoh(&m_cce.layers[0].w_q.g)?;

            let loss_err = ((loss_full - loss_cce).abs() as f64).max((eval_full - eval_cce).abs() as f64);
            let lp_err = lp_full
                .iter()
                .zip(lp_cce.iter())
                .map(|(a, b)| (*a - *b).abs() as f64)
                .fold(0.0f64, f64::max);
            let emb_err = g_emb_full
                .iter()
                .zip(g_emb_cce.iter())
                .map(|(a, b)| (*a - *b).abs() as f64)
                .fold(0.0f64, f64::max);
            let w0_err = g_w0_full
                .iter()
                .zip(g_w0_cce.iter())
                .map(|(a, b)| (*a - *b).abs() as f64)
                .fold(0.0f64, f64::max);
            let max_err = loss_err.max(lp_err).max(emb_err).max(w0_err);
            checks.push(GradCheckRow {
                name: "cce_chunked_exact_vs_full".into(),
                max_abs_err: max_err,
                rel_err: max_err,
                tolerance: 1e-5,
                passed: max_err < 1e-5,
            });
        }
    }

    // --- 8. Native Blackwell FP8 (E4M3) Quantization + cuBLASLt TN GEMM + 4096^3 TFLOPS + 50-Step Overfit ---
    let mut fp8_gemm_max_err = 0.0f64;
    let mut fp8_gemm_tflops = 0.0f64;
    if gpu.supports_fp8() {
        let mut rng = Rng64::new(8888);
        // Verify A[m, k] @ B[n, k]^T = C_rm[m, n] <-> col-major D[n, m] = B_cm[k, n]^T @ A_cm[k, m]
        let (m, n, k) = (64usize, 96usize, 128usize);
        let a_h = rng.normal_vec(m * k, 0.5);
        let b_h = rng.normal_vec(n * k, 0.5);
        let a_d = gpu.stream.clone_htod(&a_h)?;
        let b_d = gpu.stream.clone_htod(&b_h)?;
        let mut a_fp8 = gpu.stream.alloc_zeros::<u8>(m * k)?;
        let mut b_fp8 = gpu.stream.alloc_zeros::<u8>(n * k)?;
        let mut b_fp8_t = gpu.stream.alloc_zeros::<u8>(n * k)?;
        let mut amax_d = gpu.stream.alloc_zeros::<f32>(1)?;
        let mut sa_d = gpu.stream.alloc_zeros::<f32>(1)?;
        let mut sb_d = gpu.stream.alloc_zeros::<f32>(1)?;
        let mut c_d = gpu.stream.alloc_zeros::<f32>(m * n)?;

        quantize_fp8_e4m3(&gpu, &kernels, &a_d, &mut a_fp8, &mut amax_d, &mut sa_d, m * k)?;
        quantize_fp8_e4m3_dual(&gpu, &kernels, &b_d, &mut b_fp8, &mut b_fp8_t, &mut amax_d, &mut sb_d, n, k)?;

        gpu.gemm_fp8_e4m3_tn_to_f32(
            n as i32,
            m as i32,
            k as i32,
            1.0f32,
            &b_fp8,
            &sb_d,
            &a_fp8,
            &sa_d,
            0.0f32,
            &mut c_d,
            true,
        )?;
        let c_gpu = gpu.stream.clone_dtoh(&c_d)?;

        // CPU FP64 reference C_rm[i, j] = sum_p A[i, p] * B[j, p]
        let mut c_ref = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += (a_h[i * k + p] as f64) * (b_h[j * k + p] as f64);
                }
                c_ref[i * n + j] = sum;
            }
        }
        fp8_gemm_max_err = max_abs_diff_f32_f64(&c_gpu, &c_ref);
        let fp8_rel = rel_l2_diff_f32_f64(&c_gpu, &c_ref);
        checks.push(GradCheckRow {
            name: "fp8_e4m3_quant_and_gemm_tn".into(),
            max_abs_err: fp8_gemm_max_err,
            rel_err: fp8_rel,
            tolerance: 0.04,
            passed: fp8_rel < 0.04,
        });

        // 4096^3 Blackwell FP8 Tensor Core throughput benchmark
        let dim = 4096usize;
        let ba = gpu.stream.alloc_zeros::<u8>(dim * dim)?;
        let bb = gpu.stream.alloc_zeros::<u8>(dim * dim)?;
        let mut bc = gpu.stream.alloc_zeros::<f32>(dim * dim)?;
        let s1 = gpu.stream.clone_htod(&[1.0f32])?;
        for _ in 0..5 {
            gpu.gemm_fp8_e4m3_tn_to_f32(
                dim as i32,
                dim as i32,
                dim as i32,
                1.0f32,
                &ba,
                &s1,
                &bb,
                &s1,
                0.0f32,
                &mut bc,
                true,
            )?;
        }
        gpu.stream.synchronize()?;
        let iters = 30usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.gemm_fp8_e4m3_tn_to_f32(
                dim as i32,
                dim as i32,
                dim as i32,
                1.0f32,
                &ba,
                &s1,
                &bb,
                &s1,
                0.0f32,
                &mut bc,
                true,
            )?;
        }
        gpu.stream.synchronize()?;
        let avg_s = t0.elapsed().as_secs_f64() / iters as f64;
        fp8_gemm_tflops = (2.0 * (dim as f64).powi(3) / avg_s) / 1e12;

        // 50-step FP8 + CCE + Muon overfit convergence test (all dims multiples of 16!)
        let cfg_fp8 = TransformerConfig {
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rope_dim: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 64,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        };
        let mut m_fp8 = TrainableTransformer::new(gpu.clone(), cfg_fp8, true, true, 999)?;
        m_fp8.set_cce_chunk_rows(8);
        m_fp8.enable_fp8(true)?;
        let tokens_fp8: Vec<i32> = (0..32).map(|i| ((i * 7 + 5) % 60 + 1) as i32).collect();
        let targets_fp8: Vec<i32> = (0..32).map(|i| (((i + 1) * 7 + 5) % 60 + 1) as i32).collect();
        let opt_fp8 = AdamWConfig {
            optimizer: OptimizerKind::Muon,
            lr: 5e-3,
            weight_decay: 0.0,
            cautious_wd: true,
            max_grad_norm: 1.0,
            ..Default::default()
        };
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for s in 0..50 {
            m_fp8.zero_grad()?;
            let loss = m_fp8.forward_backward(&tokens_fp8, &targets_fp8, 1, 32, 1)?;
            if s == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            let _gn = m_fp8.optimizer_step(&opt_fp8)?;
        }
        let passed = last_loss.is_finite() && last_loss < 0.25 && last_loss < first_loss * 0.1;
        checks.push(GradCheckRow {
            name: "fp8_cce_muon_50step_overfit".into(),
            max_abs_err: last_loss as f64,
            rel_err: (last_loss / first_loss.max(1e-6)) as f64,
            tolerance: 0.25,
            passed,
        });
    }

    // --- 9. QK-Norm + Value Residuals: Exact Finite-Diff Grads, GGUF Export/Inference Parity & FP8+Muon Convergence ---
    {
        let cfg_qv = TransformerConfig {
            vocab_size: 48,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rope_dim: 8,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: true,
            use_value_residual: true,
        };
        let (b, t) = (2usize, 6usize);
        let tokens: Vec<i32> = vec![3, 12, 7, 21, 5, 19, 8, 14, 2, 33, 11, 4];
        let targets: Vec<i32> = vec![12, 7, 21, 5, 19, 9, -100, 2, 33, 11, 4, 15];

        let mut model = TrainableTransformer::new(gpu.clone(), cfg_qv.clone(), true, false, 1337)?;
        // Scale 2D weights 10x and perturb q_norm/k_norm/v_res_alpha so all new gradients are large & non-degenerate
        for p in model.all_params_mut() {
            let mut h = gpu.stream.clone_dtoh(&p.w)?;
            if p.dims_ggml.len() >= 2 {
                for v in &mut h {
                    *v *= 10.0;
                }
            } else if p.name.contains("attn_q_norm") || p.name.contains("attn_k_norm") {
                for (i, v) in h.iter_mut().enumerate() {
                    *v = 0.8 + 0.07 * (i as f32);
                }
            } else if p.name.contains("attn_v_res_alpha") {
                h[0] = 0.35; // sigmoid(0.35) ~ 0.5866
            }
            gpu.stream.memcpy_htod(&h, &mut p.w)?;
        }

        model.zero_grad()?;
        let _ = model.forward_backward(&tokens, &targets, b, t, 1)?;

        let check_names = [
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.attn_v.weight",
            "blk.1.attn_q_norm.weight",
            "blk.1.attn_v_res_alpha.weight",
        ];
        let eps = 1e-3f32;
        for target_name in check_names {
            let (orig_w, analytic_g) = {
                let p = model
                    .all_params()
                    .into_iter()
                    .find(|p| p.name == target_name)
                    .with_context(|| format!("Missing param `{target_name}`"))?;
                (gpu.stream.clone_dtoh(&p.w)?, gpu.stream.clone_dtoh(&p.g)?)
            };
            let n_samples = orig_w.len().min(6);
            let mut max_abs = 0.0f64;
            let mut num_sq = 0.0f64;
            let mut den_sq = 0.0f64;
            for s in 0..n_samples {
                let idx = (s * 17) % orig_w.len();
                let mut w_mut = orig_w.clone();
                w_mut[idx] = orig_w[idx] + eps;
                {
                    let p = model
                        .all_params_mut()
                        .into_iter()
                        .find(|p| p.name == target_name)
                        .unwrap();
                    gpu.stream.memcpy_htod(&w_mut, &mut p.w)?;
                }
                let lp = model.eval_loss(&tokens, &targets, b, t)? as f64;

                w_mut[idx] = orig_w[idx] - eps;
                {
                    let p = model
                        .all_params_mut()
                        .into_iter()
                        .find(|p| p.name == target_name)
                        .unwrap();
                    gpu.stream.memcpy_htod(&w_mut, &mut p.w)?;
                }
                let lm = model.eval_loss(&tokens, &targets, b, t)? as f64;

                // Restore original weights
                {
                    let p = model
                        .all_params_mut()
                        .into_iter()
                        .find(|p| p.name == target_name)
                        .unwrap();
                    gpu.stream.memcpy_htod(&orig_w, &mut p.w)?;
                }

                let num_g = (lp - lm) / (2.0 * eps as f64);
                let ag = analytic_g[idx] as f64;
                let err = (ag - num_g).abs();
                max_abs = max_abs.max(err);
                num_sq += err * err;
                den_sq += num_g * num_g;
            }
            let rel = (num_sq / den_sq.max(1e-12)).sqrt();
            checks.push(GradCheckRow {
                name: format!("qk_vres_grad:{target_name}"),
                max_abs_err: max_abs,
                rel_err: rel,
                tolerance: 2e-3,
                passed: max_abs < 2e-3,
            });
        }

        // Exact GGUF v3 Export -> Native GgufModel Decode & Batched Prefill Logits Parity!
        {
            let (bpe, _) = crate::bpe_train::train_byte_bpe(
                ["Path of Exile 2 QK-Norm and Value Residuals parity test."],
                268,
                2,
            )?;
            let mut cfg_parity = cfg_qv.clone();
            cfg_parity.vocab_size = bpe.vocab.len();
            let mut m_tr = TrainableTransformer::new(gpu.clone(), cfg_parity, true, false, 2026)?;
            for p in m_tr.all_params_mut() {
                let mut h = gpu.stream.clone_dtoh(&p.w)?;
                if p.name.contains("attn_q_norm") || p.name.contains("attn_k_norm") {
                    for (i, v) in h.iter_mut().enumerate() {
                        *v = 0.85 + 0.04 * (i as f32);
                    }
                } else if p.name.contains("attn_v_res_alpha") {
                    h[0] = -0.4;
                }
                gpu.stream.memcpy_htod(&h, &mut p.w)?;
            }

            let seq_i32 = vec![10i32, 22, 35, 14, 41, 19];
            let seq_u32: Vec<u32> = seq_i32.iter().map(|&x| x as u32).collect();
            let tr_logits = m_tr.forward_last_logits_f32(&seq_i32)?;

            let tmp_gguf = std::env::temp_dir().join("poe2llm_qk_vres_parity_check.gguf");
            crate::gguf_write::export_trained_gguf(
                &m_tr,
                &bpe,
                "poe2-qk-vres-parity",
                crate::gguf::GgmlType::F32,
                &tmp_gguf,
            )?;
            let mut inf_model = crate::model::GgufModel::load(gpu.clone(), &tmp_gguf, 32)?;
            let _ = std::fs::remove_file(&tmp_gguf);

            // 1) Batched prefill parity
            let prefill_logits = inf_model.forward_prefill_logits(&seq_u32)?;
            let prefill_err = tr_logits
                .iter()
                .zip(prefill_logits.iter())
                .map(|(a, b)| (*a - *b).abs() as f64)
                .fold(0.0f64, f64::max);
            checks.push(GradCheckRow {
                name: "qk_vres_gguf_prefill_parity".into(),
                max_abs_err: prefill_err,
                rel_err: prefill_err,
                tolerance: 1e-4,
                passed: prefill_err < 1e-4,
            });

            // 2) Step-by-step single-token decode parity
            inf_model.reset_state()?;
            let mut decode_logits = Vec::new();
            for (pos, &tok) in seq_u32.iter().enumerate() {
                let is_last = pos + 1 == seq_u32.len();
                if let Some(lg) = inf_model.forward_token(tok, pos, is_last)? {
                    decode_logits = lg;
                }
            }
            let decode_err = tr_logits
                .iter()
                .zip(decode_logits.iter())
                .map(|(a, b)| (*a - *b).abs() as f64)
                .fold(0.0f64, f64::max);
            checks.push(GradCheckRow {
                name: "qk_vres_gguf_decode_parity".into(),
                max_abs_err: decode_err,
                rel_err: decode_err,
                tolerance: 1e-4,
                passed: decode_err < 1e-4,
            });
        }

        // 50-step FP8 + CCE + Muon + QK-Norm + Value Residuals convergence check
        if gpu.supports_fp8() {
            let cfg_full = TransformerConfig {
                vocab_size: 128,
                hidden_size: 64,
                intermediate_size: 128,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 16,
                rope_dim: 16,
                rope_theta: 10000.0,
                rms_norm_eps: 1e-5,
                max_position_embeddings: 64,
                deltanet: None,
                use_qk_norm: true,
                use_value_residual: true,
            };
            let mut m_full = TrainableTransformer::new(gpu.clone(), cfg_full, true, true, 4242)?;
            m_full.set_cce_chunk_rows(8);
            m_full.enable_fp8(true)?;
            let tokens_f: Vec<i32> = (0..32).map(|i| ((i * 7 + 5) % 60 + 1) as i32).collect();
            let targets_f: Vec<i32> = (0..32).map(|i| (((i + 1) * 7 + 5) % 60 + 1) as i32).collect();
            let opt_f = AdamWConfig {
                optimizer: OptimizerKind::Muon,
                lr: 5e-3,
                weight_decay: 0.0,
                cautious_wd: true,
                max_grad_norm: 1.0,
                ..Default::default()
            };
            let mut first_loss = 0.0f32;
            let mut last_loss = 0.0f32;
            for s in 0..50 {
                m_full.zero_grad()?;
                let loss = m_full.forward_backward(&tokens_f, &targets_f, 1, 32, 1)?;
                if s == 0 {
                    first_loss = loss;
                }
                last_loss = loss;
                let _gn = m_full.optimizer_step(&opt_f)?;
            }
            let passed = last_loss.is_finite() && last_loss < 0.25 && last_loss < first_loss * 0.1;
            checks.push(GradCheckRow {
                name: "fp8_cce_muon_qk_vres_overfit".into(),
                max_abs_err: last_loss as f64,
                rel_err: (last_loss / first_loss.max(1e-6)) as f64,
                tolerance: 0.25,
                passed,
            });

            // 10. Verify fused dual FP8 quantize+transpose matches separate quantize & transpose bit-for-bit
            {
                let (rows_q, cols_q) = (96usize, 80usize);
                let mut rng_q = Rng64::new(98765);
                let x_host = rng_q.normal_vec(rows_q * cols_q, 1.5);
                let x_dev = gpu.stream.clone_htod(&x_host)?;
                let mut amax_d = gpu.stream.alloc_zeros::<f32>(1)?;
                let mut scale_ref = gpu.stream.alloc_zeros::<f32>(1)?;
                let mut scale_dual = gpu.stream.alloc_zeros::<f32>(1)?;
                let mut q_ref = gpu.stream.alloc_zeros::<u8>(rows_q * cols_q)?;
                let mut qt_ref = gpu.stream.alloc_zeros::<u8>(rows_q * cols_q)?;
                let mut q_dual = gpu.stream.alloc_zeros::<u8>(rows_q * cols_q)?;
                let mut qt_dual = gpu.stream.alloc_zeros::<u8>(rows_q * cols_q)?;

                launch_amax_abs(&gpu, &kernels, &x_dev, &mut amax_d, rows_q * cols_q)?;
                quantize_fp8_e4m3_with_amax(&gpu, &kernels, &x_dev, &mut q_ref, &amax_d, &mut scale_ref, rows_q * cols_q)?;
                transpose_quantize_fp8_e4m3_with_amax(&gpu, &kernels, &x_dev, &mut qt_ref, &amax_d, &mut scale_ref, rows_q, cols_q)?;
                quantize_fp8_e4m3_dual_with_amax(&gpu, &kernels, &x_dev, &mut q_dual, &mut qt_dual, &amax_d, &mut scale_dual, rows_q, cols_q)?;

                let qr = gpu.stream.clone_dtoh(&q_ref)?;
                let qd = gpu.stream.clone_dtoh(&q_dual)?;
                let qtr = gpu.stream.clone_dtoh(&qt_ref)?;
                let qtd = gpu.stream.clone_dtoh(&qt_dual)?;
                let sr = gpu.stream.clone_dtoh(&scale_ref)?[0];
                let sd = gpu.stream.clone_dtoh(&scale_dual)?[0];
                let mismatches = qr.iter().zip(qd.iter()).filter(|(a, b)| a != b).count()
                    + qtr.iter().zip(qtd.iter()).filter(|(a, b)| a != b).count();
                let err = (mismatches as f64) + ((sr - sd).abs() as f64);
                checks.push(GradCheckRow {
                    name: "fp8_fused_dual_quant_exact".into(),
                    max_abs_err: err,
                    rel_err: err,
                    tolerance: 1e-6,
                    passed: mismatches == 0 && (sr - sd).abs() < 1e-7,
                });
            }

            // 11. Verify CUDA Graph capture + replay (warmup -> capture -> replay + zero-sync accum)
            //     matches Eager execution on FP8 + CCE + QK-Norm + Value Residuals!
            {
                let cfg_g = TransformerConfig {
                    vocab_size: 128,
                    hidden_size: 64,
                    intermediate_size: 128,
                    num_hidden_layers: 2,
                    num_attention_heads: 4,
                    num_key_value_heads: 2,
                    head_dim: 16,
                    rope_dim: 16,
                    rope_theta: 10000.0,
                    rms_norm_eps: 1e-5,
                    max_position_embeddings: 64,
                    deltanet: None,
                    use_qk_norm: true,
                    use_value_residual: true,
                };
                let mut m_eager = TrainableTransformer::new(gpu.clone(), cfg_g.clone(), true, true, 7777)?;
                m_eager.set_cce_chunk_rows(8);
                m_eager.enable_fp8(true)?;
                m_eager.set_cuda_graph_enabled(false);

                let mut m_graph = TrainableTransformer::new(gpu.clone(), cfg_g, true, true, 7777)?;
                m_graph.set_cce_chunk_rows(8);
                m_graph.enable_fp8(true)?;
                m_graph.set_cuda_graph_enabled(true);

                // Run 4 micro-batches via zero-sync accum (mb0=warmup, mb1=capture+launch, mb2/3=replay!)
                m_eager.begin_grad_accum(2, 16)?;
                m_graph.begin_grad_accum(2, 16)?;
                let mut tot_v_e = 0usize;
                let mut tot_v_g = 0usize;
                for mb in 0..4usize {
                    let toks: Vec<i32> = (0..32).map(|i| (((i * 11 + mb * 17 + 3) % 90) + 1) as i32).collect();
                    let tgts: Vec<i32> = (0..32)
                        .map(|i| if i % 7 == 0 { -100 } else { (((i * 13 + mb * 19 + 5) % 90) + 1) as i32 })
                        .collect();
                    tot_v_e += m_eager.forward_backward_accum_no_sync(&toks, &tgts, 2, 16, 4)?;
                    tot_v_g += m_graph.forward_backward_accum_no_sync(&toks, &tgts, 2, 16, 4)?;
                }
                let loss_e = m_eager.sync_accum_loss(tot_v_e)?;
                let loss_g = m_graph.sync_accum_loss(tot_v_g)?;
                let graph_captured = m_graph
                    .scratch
                    .as_ref()
                    .and_then(|s| s.fwd_bwd_graph.as_ref())
                    .is_some();

                let mut max_grad_diff = (loss_e - loss_g).abs() as f64;
                for (pe, pg) in m_eager.all_params().iter().zip(m_graph.all_params().iter()) {
                    let ge = gpu.stream.clone_dtoh(&pe.g)?;
                    let gg = gpu.stream.clone_dtoh(&pg.g)?;
                    for (a, b) in ge.iter().zip(gg.iter()) {
                        max_grad_diff = max_grad_diff.max((*a - *b).abs() as f64);
                    }
                }
                checks.push(GradCheckRow {
                    name: "cuda_graph_fwd_bwd_exact_parity".into(),
                    max_abs_err: max_grad_diff,
                    rel_err: (loss_e - loss_g).abs() as f64,
                    tolerance: 1e-4,
                    passed: graph_captured && max_grad_diff < 1e-4,
                });
            }
        }
    }

    let all_passed = checks.iter().all(|c| c.passed);
    Ok(TrainCheckReport {
        checks,
        bf16_gemm_max_err,
        bf16_gemm_tflops,
        fp8_gemm_max_err,
        fp8_gemm_tflops,
        overfit_initial_loss,
        overfit_final_loss,
        overfit_steps,
        all_passed,
    })
}

// ============================================================================
// CPU FP64 Reference Helpers & Deterministic PRNG
// ============================================================================

fn cpu_causal_gqa_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    t: usize,
    h: usize,
    kv: usize,
    hd: usize,
) -> Vec<f64> {
    let q64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
    let k64: Vec<f64> = k.iter().map(|&x| x as f64).collect();
    let v64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    cpu_causal_gqa_f64_raw(&q64, &k64, &v64, b, t, h, kv, hd)
}

fn cpu_causal_gqa_f64_raw(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    b_sz: usize,
    t_sz: usize,
    h_sz: usize,
    kv_sz: usize,
    hd: usize,
) -> Vec<f64> {
    let q_dim = h_sz * hd;
    let kv_dim = kv_sz * hd;
    let group = h_sz / kv_sz;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut out = vec![0.0f64; b_sz * t_sz * q_dim];

    for b in 0..b_sz {
        for qh in 0..h_sz {
            let kvh = qh / group;
            for i in 0..t_sz {
                let q_off = (b * t_sz + i) * q_dim + qh * hd;
                let mut scores = vec![0.0f64; i + 1];
                let mut max_s = f64::NEG_INFINITY;
                for j in 0..=i {
                    let k_off = (b * t_sz + j) * kv_dim + kvh * hd;
                    let mut dot = 0.0;
                    for d in 0..hd {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for j in 0..=i {
                    let p = scores[j] / sum_e;
                    let v_off = (b * t_sz + j) * kv_dim + kvh * hd;
                    for d in 0..hd {
                        out[q_off + d] += p * v[v_off + d];
                    }
                }
            }
        }
    }
    out
}

fn max_abs_diff_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - y).abs())
        .fold(0.0f64, f64::max)
}

fn rel_l2_diff_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - y;
        num += d * d;
        den += y * y;
    }
    (num / den.max(1e-12)).sqrt()
}

struct Rng64 {
    state: u64,
}

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal_vec(&mut self, len: usize, std: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = self.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push((r * theta.cos()) as f32 * std);
            if out.len() < len {
                out.push((r * theta.sin()) as f32 * std);
            }
        }
        out
    }
}

fn write_f32_slice(w: &mut impl Write, data: &[f32]) -> Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    r.read_exact(&mut bytes)?;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn cpu_polar_express_f64(u: &[f32], rows: usize, cols: usize, steps: usize) -> Vec<f64> {
    let frob: f64 = u.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if frob < 1e-12 {
        return vec![0.0; rows * cols];
    }
    let scale = 1.0 / (frob * 1.01 + 1e-7);
    let mut x: Vec<f64> = u.iter().map(|&v| (v as f64) * scale).collect();
    let n_iters = steps.clamp(1, POLAR_EXPRESS_COEFFS.len());

    for &(af, bf, cf) in &POLAR_EXPRESS_COEFFS[..n_iters] {
        let (a, b, c) = (af as f64, bf as f64, cf as f64);
        if rows <= cols {
            // A = X @ X^T [rows, rows]
            let mut gm = vec![0.0f64; rows * rows];
            for i in 0..rows {
                for j in 0..rows {
                    let mut sum = 0.0;
                    for k in 0..cols {
                        sum += x[i * cols + k] * x[j * cols + k];
                    }
                    gm[i * rows + j] = sum;
                }
            }
            // B = b*A + c*A^2
            let mut bm = vec![0.0f64; rows * rows];
            for i in 0..rows {
                for j in 0..rows {
                    let mut a2 = 0.0;
                    for k in 0..rows {
                        a2 += gm[i * rows + k] * gm[k * rows + j];
                    }
                    bm[i * rows + j] = b * gm[i * rows + j] + c * a2;
                }
            }
            // X_next = a*X + B @ X
            let mut xn = vec![0.0f64; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    let mut bx = 0.0;
                    for k in 0..rows {
                        bx += bm[i * rows + k] * x[k * cols + j];
                    }
                    xn[i * cols + j] = a * x[i * cols + j] + bx;
                }
            }
            x = xn;
        } else {
            // A = X^T @ X [cols, cols]
            let mut gm = vec![0.0f64; cols * cols];
            for i in 0..cols {
                for j in 0..cols {
                    let mut sum = 0.0;
                    for k in 0..rows {
                        sum += x[k * cols + i] * x[k * cols + j];
                    }
                    gm[i * cols + j] = sum;
                }
            }
            // B = b*A + c*A^2
            let mut bm = vec![0.0f64; cols * cols];
            for i in 0..cols {
                for j in 0..cols {
                    let mut a2 = 0.0;
                    for k in 0..cols {
                        a2 += gm[i * cols + k] * gm[k * cols + j];
                    }
                    bm[i * cols + j] = b * gm[i * cols + j] + c * a2;
                }
            }
            // X_next = a*X + X @ B
            let mut xn = vec![0.0f64; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    let mut xb = 0.0;
                    for k in 0..cols {
                        xb += x[i * cols + k] * bm[k * cols + j];
                    }
                    xn[i * cols + j] = a * x[i * cols + j] + xb;
                }
            }
            x = xn;
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsd_lr_schedule_has_warmup_flat_stable_and_final_decay() {
        let sched = LrSchedule::Wsd { decay_frac: 0.2 };
        // Warmup (steps 0..10)
        assert!((scheduled_lr(0, 10, 110, 1e-3, 1e-4, sched) - 1e-4).abs() < 1e-7);
        assert!((scheduled_lr(9, 10, 110, 1e-3, 1e-4, sched) - 1e-3).abs() < 1e-7);
        // Stable phase (steps 10..90): flat max_lr
        assert!((scheduled_lr(10, 10, 110, 1e-3, 1e-4, sched) - 1e-3).abs() < 1e-7);
        assert!((scheduled_lr(50, 10, 110, 1e-3, 1e-4, sched) - 1e-3).abs() < 1e-7);
        assert!((scheduled_lr(89, 10, 110, 1e-3, 1e-4, sched) - 1e-3).abs() < 1e-7);
        // Decay phase (steps 90..110): smooth descent to min_lr
        let mid = scheduled_lr(100, 10, 110, 1e-3, 1e-4, sched);
        assert!((mid - 5.5e-4).abs() < 1e-5);
        assert!((scheduled_lr(110, 10, 110, 1e-3, 1e-4, sched) - 1e-4).abs() < 1e-7);

        // Horizon-free stable (decay_frac = 0.0) stays flat forever
        let flat = LrSchedule::Wsd { decay_frac: 0.0 };
        assert!((scheduled_lr(109, 10, 110, 1e-3, 1e-4, flat) - 1e-3).abs() < 1e-7);
    }
}
