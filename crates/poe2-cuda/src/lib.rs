//! Low-level Rust + CUDA 13.1 layer built directly on `cudarc`, cuBLAS, and NVRTC.
//!
//! Zero ML framework abstractions: every kernel is explicit CUDA C compiled to PTX
//! targeting the active GPU compute capability (e.g., `compute_120` on RTX 5090).

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub use cudarc;

use anyhow::{Context, Result, bail};
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::cublaslt::{result as lt_result, sys as lt_sys};
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};

const SMOKE_KERNELS_CU: &str = include_str!("../../../kernels/smoke.cu");

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub nvrtc_arch: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct GpuSmokeReport {
    pub device: DeviceInfo,
    pub vec_add_elems: usize,
    pub vec_add_max_err: f32,
    pub vec_add_ms: f64,
    pub rmsnorm_rows: usize,
    pub rmsnorm_hidden: usize,
    pub rmsnorm_max_err: f64,
    pub rmsnorm_ms: f64,
    pub sgemm_verify_max_err: f64,
    pub sgemm_bench_dim: usize,
    pub sgemm_bench_ms: f64,
    pub sgemm_tflops: f64,
}

struct CachedFp8Plan {
    desc: lt_sys::cublasLtMatmulDesc_t,
    a_layout: lt_sys::cublasLtMatrixLayout_t,
    b_layout: lt_sys::cublasLtMatrixLayout_t,
    d_layout: lt_sys::cublasLtMatrixLayout_t,
    algo: lt_sys::cublasLtMatmulAlgo_t,
}

unsafe impl Send for CachedFp8Plan {}
unsafe impl Sync for CachedFp8Plan {}

struct CublasLtState {
    handle: lt_sys::cublasLtHandle_t,
    workspace: CudaSlice<u8>,
    workspace_bytes: usize,
    plan_cache: Mutex<HashMap<(i32, i32, i32, u8, u8), CachedFp8Plan>>,
}

unsafe impl Send for CublasLtState {}
unsafe impl Sync for CublasLtState {}

impl CublasLtState {
    fn new(stream: &Arc<CudaStream>, compute_major: i32) -> Result<Self> {
        let handle = lt_result::create_handle()
            .map_err(|e| anyhow::anyhow!("cublasLtCreate failed: {e}"))?;
        // NVIDIA recommendation: 32 MiB workspace on Hopper/Blackwell (sm_90+), 4 MiB otherwise
        let workspace_bytes = if compute_major >= 9 {
            32 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        };
        let workspace = stream.alloc_zeros::<u8>(workspace_bytes)?;
        Ok(Self {
            handle,
            workspace,
            workspace_bytes,
            plan_cache: Mutex::new(HashMap::new()),
        })
    }
}

impl Drop for CublasLtState {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.plan_cache.lock() {
            for (_, p) in guard.drain() {
                unsafe {
                    let _ = lt_result::destroy_matrix_layout(p.d_layout);
                    let _ = lt_result::destroy_matrix_layout(p.b_layout);
                    let _ = lt_result::destroy_matrix_layout(p.a_layout);
                    let _ = lt_result::destroy_matmul_desc(p.desc);
                }
            }
        }
        if !self.handle.is_null() {
            let _ = unsafe { lt_result::destroy_handle(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct GpuContext {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub blas: CudaBlas,
    blas_lt: Option<CublasLtState>,
    pub info: DeviceInfo,
}

impl GpuContext {
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)
            .with_context(|| format!("Failed to initialize CUDA context on device {ordinal}"))?;
        // Single dedicated non-default stream with event tracking disabled:
        // 1. Eliminates thousands of per-kernel cuEventRecord / cuStreamWaitEvent calls per step.
        // 2. Enables zero-overhead CUDA Graph capture (legacy NULL stream 0 cannot be captured).
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx
            .new_stream()
            .context("Failed to create dedicated CUDA stream")?;

        let name = ctx.name().context("Failed to query CUDA device name")?;
        let compute_major = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .context("Failed to query compute capability major")?;
        let compute_minor = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .context("Failed to query compute capability minor")?;

        ctx.bind_to_thread()
            .context("Failed to bind CUDA context to current thread")?;
        let (free_vram_bytes, total_vram_bytes) =
            cudarc::driver::result::mem_get_info().context("Failed to query CUDA VRAM info")?;

        let nvrtc_arch = nvrtc_arch_for(compute_major, compute_minor);

        let info = DeviceInfo {
            ordinal,
            name,
            compute_major,
            compute_minor,
            total_vram_bytes,
            free_vram_bytes,
            nvrtc_arch,
        };

        ensure_cuda_toolkit_dlls_available(&info)?;

        let blas = CudaBlas::new(stream.clone())
            .context("Failed to initialize cuBLAS handle on default stream")?;

        let blas_lt = match CublasLtState::new(&stream, info.compute_major) {
            Ok(lt) => Some(lt),
            Err(e) => {
                tracing::warn!("cuBLASLt unavailable (FP8 disabled): {e}");
                None
            }
        };

        Ok(Self {
            ctx,
            stream,
            blas,
            blas_lt,
            info,
        })
    }

    pub fn supports_fp8(&self) -> bool {
        let sm = self.info.compute_major * 10 + self.info.compute_minor;
        sm >= 89 && self.blas_lt.is_some()
    }

    /// Compiles a `.cu` source string into a `CudaModule` targeting this GPU.
    ///
    /// Compiles directly to native SASS CUBIN (`sm_XX`) via NVRTC so kernels run directly
    /// on the GPU without driver PTX ISA version mismatches (e.g. CUDA Toolkit 13.5 + Driver 13.3).
    pub fn compile_module(&self, src: &str, name: &str) -> Result<Arc<CudaModule>> {
        let sm_arch = format!("sm_{}{}", self.info.compute_major, self.info.compute_minor);
        match compile_cubin_nvrtc(src, name, &sm_arch) {
            Ok(cubin) => self
                .ctx
                .load_module(Ptx::from_binary(cubin))
                .with_context(|| format!("Failed to load native {sm_arch} CUBIN for `{name}`")),
            Err(cubin_err) => {
                tracing::warn!(
                    "Native CUBIN compilation for {sm_arch} failed ({cubin_err}); falling back to PTX"
                );
                let opts = CompileOptions {
                    arch: self.info.nvrtc_arch,
                    use_fast_math: Some(false),
                    ..Default::default()
                };
                let ptx = compile_ptx_with_opts(src, opts).with_context(|| {
                    format!(
                        "NVRTC PTX compilation failed for `{name}` (arch={:?})",
                        self.info.nvrtc_arch
                    )
                })?;
                self.ctx
                    .load_module(ptx)
                    .with_context(|| format!("Failed to load PTX module `{name}`"))
            }
        }
    }

    /// Mixed-precision Tensor Core BF16 x BF16 -> FP32 cuBLAS GEMM (`cublasGemmEx` with `CUBLAS_COMPUTE_32F`).
    /// Accepts either full `CudaSlice` or zero-copy `CudaView`/`CudaViewMut` slices.
    /// Arguments follow standard column-major cuBLAS conventions.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_to_f32<A, B, C>(
        &self,
        transa: cudarc::cublas::sys::cublasOperation_t,
        transb: cudarc::cublas::sys::cublasOperation_t,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: &A,
        lda: i32,
        b: &B,
        ldb: i32,
        beta: f32,
        c: &mut C,
        ldc: i32,
    ) -> Result<()>
    where
        A: DevicePtr<u16>,
        B: DevicePtr<u16>,
        C: DevicePtrMut<f32>,
    {
        use cudarc::cublas::{result, sys};
        let (a_ptr, _ra) = a.device_ptr(&self.stream);
        let (b_ptr, _rb) = b.device_ptr(&self.stream);
        let (c_ptr, _rc) = c.device_ptr_mut(&self.stream);
        unsafe {
            result::gemm_ex(
                *self.blas.handle(),
                transa,
                transb,
                m,
                n,
                k,
                (&alpha as *const f32).cast(),
                a_ptr as *const _,
                sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                b_ptr as *const _,
                sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                (&beta as *const f32).cast(),
                c_ptr as *mut _,
                sys::cudaDataType_t::CUDA_R_32F,
                ldc,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
            .map_err(|e| anyhow::anyhow!("cublasGemmEx BF16->F32 failed: {e}"))?;
        }
        Ok(())
    }

    /// Native Ada/Hopper/Blackwell FP8 (`E4M3 x E4M3 -> FP32`) `cublasLtMatmul` in `TN` layout:
    /// `D[m, n] = alpha * (a_scale * A^T) @ (b_scale * B) + beta * D` (column-major),
    /// where `A` is `[k, m]` col-major `u8` (`E4M3`), `B` is `[k, n]` col-major `u8` (`E4M3`),
    /// `D` is `[m, n]` col-major `f32`, and `a_scale`/`b_scale` are 1-element device `f32` dequant scales.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8_e4m3_tn_to_f32<A, B, C, SA, SB>(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: &A,
        a_scale: &SA,
        b: &B,
        b_scale: &SB,
        beta: f32,
        d: &mut C,
        fast_accum: bool,
    ) -> Result<()>
    where
        A: DevicePtr<u8>,
        B: DevicePtr<u8>,
        C: DevicePtrMut<f32>,
        SA: DevicePtr<f32>,
        SB: DevicePtr<f32>,
    {
        let lt = self
            .blas_lt
            .as_ref()
            .context("cuBLASLt is not initialized on this GPU")?;
        if m % 16 != 0 || n % 16 != 0 || k % 16 != 0 {
            bail!(
                "cuBLASLt FP8 TN requires m,n,k multiples of 16 (got m={m}, n={n}, k={k})"
            );
        }

        use cudarc::cublas::sys::cublasOperation_t;
        let (a_ptr, _ra) = a.device_ptr(&self.stream);
        let (b_ptr, _rb) = b.device_ptr(&self.stream);
        let (d_ptr, _rd) = d.device_ptr_mut(&self.stream);
        let (sa_ptr, _rsa) = a_scale.device_ptr(&self.stream);
        let (sb_ptr, _rsb) = b_scale.device_ptr(&self.stream);
        let (ws_ptr, _rws) = lt.workspace.device_ptr(&self.stream);

        let a_scale_dev: *const c_void = sa_ptr as *const c_void;
        let b_scale_dev: *const c_void = sb_ptr as *const c_void;

        let cache_key = (m, n, k, u8::from(beta != 0.0), u8::from(fast_accum));
        let mut guard = lt.plan_cache.lock().unwrap();
        if !guard.contains_key(&cache_key) {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescCreate failed: {e}"))?;
            let a_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                m as u64,
                k as i64,
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatrixLayoutCreate(A) failed: {e}"))?;
            let b_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                n as u64,
                k as i64,
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatrixLayoutCreate(B) failed: {e}"))?;
            let d_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_32F,
                m as u64,
                n as u64,
                m as i64,
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatrixLayoutCreate(D) failed: {e}"))?;

            let transa = cublasOperation_t::CUBLAS_OP_T;
            let transb = cublasOperation_t::CUBLAS_OP_N;
            let fast_acc: i8 = if fast_accum { 1 } else { 0 };
            let init_res = (|| -> Result<lt_sys::cublasLtMatmulAlgo_t> {
                unsafe {
                    lt_result::set_matmul_desc_attribute(
                        desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                        (&transa as *const cublasOperation_t).cast(),
                        std::mem::size_of::<cublasOperation_t>(),
                    )?;
                    lt_result::set_matmul_desc_attribute(
                        desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                        (&transb as *const cublasOperation_t).cast(),
                        std::mem::size_of::<cublasOperation_t>(),
                    )?;
                    lt_result::set_matmul_desc_attribute(
                        desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                        (&fast_acc as *const i8).cast(),
                        std::mem::size_of::<i8>(),
                    )?;
                    lt_result::set_matmul_desc_attribute(
                        desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        (&a_scale_dev as *const *const c_void).cast(),
                        std::mem::size_of::<*const c_void>(),
                    )?;
                    lt_result::set_matmul_desc_attribute(
                        desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        (&b_scale_dev as *const *const c_void).cast(),
                        std::mem::size_of::<*const c_void>(),
                    )?;
                }
                let pref = lt_result::create_matmul_pref()
                    .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceCreate failed: {e}"))?;
                let heuristic = unsafe {
                    lt_result::set_matmul_pref_attribute(
                        pref,
                        lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        (&lt.workspace_bytes as *const usize).cast(),
                        std::mem::size_of::<usize>(),
                    )
                    .and_then(|_| {
                        lt_result::get_matmul_algo_heuristic(
                            lt.handle,
                            desc,
                            a_layout,
                            b_layout,
                            d_layout,
                            d_layout,
                            pref,
                        )
                    })
                };
                let _ = unsafe { lt_result::destroy_matmul_pref(pref) };
                Ok(heuristic
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "cublasLtMatmulAlgoGetHeuristic FP8 TN (m={m},n={n},k={k},beta={beta}) failed: {e}"
                        )
                    })?
                    .algo)
            })();

            match init_res {
                Ok(algo) => {
                    guard.insert(
                        cache_key,
                        CachedFp8Plan {
                            desc,
                            a_layout,
                            b_layout,
                            d_layout,
                            algo,
                        },
                    );
                }
                Err(e) => {
                    unsafe {
                        let _ = lt_result::destroy_matrix_layout(d_layout);
                        let _ = lt_result::destroy_matrix_layout(b_layout);
                        let _ = lt_result::destroy_matrix_layout(a_layout);
                        let _ = lt_result::destroy_matmul_desc(desc);
                    }
                    return Err(e);
                }
            }
        }

        let plan = guard.get(&cache_key).expect("plan inserted");
        unsafe {
            lt_result::set_matmul_desc_attribute(
                plan.desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                (&a_scale_dev as *const *const c_void).cast(),
                std::mem::size_of::<*const c_void>(),
            )
            .map_err(|e| anyhow::anyhow!("set A_SCALE_POINTER failed: {e}"))?;
            lt_result::set_matmul_desc_attribute(
                plan.desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                (&b_scale_dev as *const *const c_void).cast(),
                std::mem::size_of::<*const c_void>(),
            )
            .map_err(|e| anyhow::anyhow!("set B_SCALE_POINTER failed: {e}"))?;

            lt_result::matmul(
                lt.handle,
                plan.desc,
                (&alpha as *const f32).cast(),
                (&beta as *const f32).cast(),
                a_ptr as *const c_void,
                plan.a_layout,
                b_ptr as *const c_void,
                plan.b_layout,
                d_ptr as *const c_void,
                plan.d_layout,
                d_ptr as *mut c_void,
                plan.d_layout,
                &plan.algo as *const lt_sys::cublasLtMatmulAlgo_t,
                ws_ptr as *mut c_void,
                lt.workspace_bytes,
                self.stream.cu_stream().cast(),
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "cublasLtMatmul FP8 TN (m={m},n={n},k={k},beta={beta}) failed: {e}"
                )
            })?;
        }
        Ok(())
    }

    /// Runs Milestone 1 end-to-end GPU verification:
    /// 1. NVRTC compiles `kernels/smoke.cu` to native SASS CUBIN (`sm_XX`).
    /// 2. Launches `vec_add_f32` and checks numerical error against CPU.
    /// 3. Launches `rmsnorm_f32` on a `[256 x 4096]` tensor and verifies against CPU FP64.
    /// 4. Runs cuBLAS SGEMM exact check (`128x256x64`) + `2048^3` TFLOPS benchmark.
    pub fn run_smoke_test(&self) -> Result<GpuSmokeReport> {
        let module = self.compile_module(SMOKE_KERNELS_CU, "smoke.cu")?;
        let vec_add_fn = module
            .load_function("vec_add_f32")
            .context("Failed to load vec_add_f32 kernel")?;
        let rmsnorm_fn = module
            .load_function("rmsnorm_f32")
            .context("Failed to load rmsnorm_f32 kernel")?;

        // --- 1. Custom kernel: vec_add_f32 ---
        let vec_add_elems = 1_048_576usize;
        let a_host: Vec<f32> = (0..vec_add_elems)
            .map(|i| ((i % 997) as f32) * 0.013 - 3.5)
            .collect();
        let b_host: Vec<f32> = (0..vec_add_elems)
            .map(|i| ((i % 733) as f32) * 0.019 + 1.25)
            .collect();

        let a_dev = self.stream.clone_htod(&a_host)?;
        let b_dev = self.stream.clone_htod(&b_host)?;
        let mut out_dev = self.stream.alloc_zeros::<f32>(vec_add_elems)?;

        let n_i32 = vec_add_elems as i32;
        let cfg = LaunchConfig::for_num_elems(vec_add_elems as u32);

        self.stream.synchronize()?;
        let t0 = Instant::now();
        unsafe {
            self.stream
                .launch_builder(&vec_add_fn)
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(&mut out_dev)
                .arg(&n_i32)
                .launch(cfg)?;
        }
        self.stream.synchronize()?;
        let vec_add_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        let out_host = self.stream.clone_dtoh(&out_dev)?;
        let mut vec_add_max_err = 0.0f32;
        for i in 0..vec_add_elems {
            let err = (out_host[i] - (a_host[i] + b_host[i])).abs();
            if err > vec_add_max_err {
                vec_add_max_err = err;
            }
        }
        if vec_add_max_err > 1e-5 {
            bail!("vec_add_f32 numerical error too high: {vec_add_max_err}");
        }

        // --- 2. Custom LLM kernel: rmsnorm_f32 [256 x 4096] ---
        let rmsnorm_rows = 256usize;
        let rmsnorm_hidden = 4096usize;
        let eps = 1e-5f32;

        let x_host: Vec<f32> = (0..rmsnorm_rows * rmsnorm_hidden)
            .map(|i| (((i * 37 + 11) % 1021) as f32) * 0.004 - 2.0)
            .collect();
        let w_host: Vec<f32> = (0..rmsnorm_hidden)
            .map(|i| 0.5 + ((i % 251) as f32) * 0.004)
            .collect();

        let x_dev = self.stream.clone_htod(&x_host)?;
        let w_dev = self.stream.clone_htod(&w_host)?;
        let mut rms_out_dev = self.stream.alloc_zeros::<f32>(rmsnorm_rows * rmsnorm_hidden)?;

        let threads = 256u32;
        let rms_cfg = LaunchConfig {
            grid_dim: (rmsnorm_rows as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
        };
        let hidden_i32 = rmsnorm_hidden as i32;

        self.stream.synchronize()?;
        let t1 = Instant::now();
        unsafe {
            self.stream
                .launch_builder(&rmsnorm_fn)
                .arg(&x_dev)
                .arg(&w_dev)
                .arg(&mut rms_out_dev)
                .arg(&hidden_i32)
                .arg(&eps)
                .launch(rms_cfg)?;
        }
        self.stream.synchronize()?;
        let rmsnorm_ms = t1.elapsed().as_secs_f64() * 1_000.0;

        let rms_out_host = self.stream.clone_dtoh(&rms_out_dev)?;
        let rmsnorm_ref = cpu_rmsnorm_f64(&x_host, &w_host, rmsnorm_rows, rmsnorm_hidden, eps as f64);
        let rmsnorm_max_err = rms_out_host
            .iter()
            .zip(rmsnorm_ref.iter())
            .map(|(&g, &r)| ((g as f64) - r).abs())
            .fold(0.0f64, f64::max);
        if rmsnorm_max_err > 1e-4 {
            bail!("rmsnorm_f32 numerical error too high vs CPU FP64: {rmsnorm_max_err}");
        }

        // --- 3. cuBLAS SGEMM exact numerical verification (row-major via B^T * A^T trick) ---
        // Row-major C[m, n] = A[m, k] * B[k, n]
        // Equivalent in column-major cuBLAS: C_cm[n, m] = B_cm[n, k] * A_cm[k, m]
        let (m, k, n) = (128usize, 256usize, 64usize);
        let mat_a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 101) as f32) * 0.02 - 1.0)
            .collect();
        let mat_b: Vec<f32> = (0..k * n)
            .map(|i| (((i * 29 + 7) % 103) as f32) * 0.02 - 1.0)
            .collect();

        let mat_a_dev = self.stream.clone_htod(&mat_a)?;
        let mat_b_dev = self.stream.clone_htod(&mat_b)?;
        let mut mat_c_dev = self.stream.alloc_zeros::<f32>(m * n)?;

        let verify_cfg = GemmConfig {
            transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha: 1.0f32,
            lda: n as i32,
            ldb: k as i32,
            beta: 0.0f32,
            ldc: n as i32,
        };
        unsafe {
            self.blas
                .gemm(verify_cfg, &mat_b_dev, &mat_a_dev, &mut mat_c_dev)?;
        }
        self.stream.synchronize()?;
        let mat_c_host = self.stream.clone_dtoh(&mat_c_dev)?;
        let mat_c_ref = cpu_matmul_row_major_f64(&mat_a, &mat_b, m, k, n);
        let sgemm_verify_max_err = mat_c_host
            .iter()
            .zip(mat_c_ref.iter())
            .map(|(&g, &r)| ((g as f64) - r).abs())
            .fold(0.0f64, f64::max);
        if sgemm_verify_max_err > 1e-3 {
            bail!("cuBLAS SGEMM numerical error too high vs CPU FP64: {sgemm_verify_max_err}");
        }

        // --- 4. cuBLAS SGEMM throughput benchmark (2048 x 2048 x 2048) ---
        let dim = 2048usize;
        let bench_a = self.stream.clone_htod(&vec![0.01f32; dim * dim])?;
        let bench_b = self.stream.clone_htod(&vec![0.02f32; dim * dim])?;
        let mut bench_c = self.stream.alloc_zeros::<f32>(dim * dim)?;

        let bench_cfg = GemmConfig {
            transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            m: dim as i32,
            n: dim as i32,
            k: dim as i32,
            alpha: 1.0f32,
            lda: dim as i32,
            ldb: dim as i32,
            beta: 0.0f32,
            ldc: dim as i32,
        };

        // Warmup
        for _ in 0..3 {
            unsafe {
                self.blas
                    .gemm(bench_cfg, &bench_b, &bench_a, &mut bench_c)?;
            }
        }
        self.stream.synchronize()?;

        let iters = 20usize;
        let t2 = Instant::now();
        for _ in 0..iters {
            unsafe {
                self.blas
                    .gemm(bench_cfg, &bench_b, &bench_a, &mut bench_c)?;
            }
        }
        self.stream.synchronize()?;
        let total_secs = t2.elapsed().as_secs_f64();
        let avg_secs = total_secs / iters as f64;
        let flops = 2.0 * (dim as f64) * (dim as f64) * (dim as f64);
        let sgemm_tflops = (flops / avg_secs) / 1e12;

        Ok(GpuSmokeReport {
            device: self.info.clone(),
            vec_add_elems,
            vec_add_max_err,
            vec_add_ms,
            rmsnorm_rows,
            rmsnorm_hidden,
            rmsnorm_max_err,
            rmsnorm_ms,
            sgemm_verify_max_err,
            sgemm_bench_dim: dim,
            sgemm_bench_ms: avg_secs * 1_000.0,
            sgemm_tflops,
        })
    }
}

fn compile_cubin_nvrtc(src: &str, name: &str, sm_arch: &str) -> Result<Vec<u8>> {
    use cudarc::nvrtc::{result, sys};

    let c_src = CString::new(src).context("CUDA source contains interior NUL byte")?;
    let c_name = CString::new(name).context("CUDA module name contains interior NUL byte")?;
    let prog = result::create_program(&c_src, Some(&c_name))
        .map_err(|e| anyhow::anyhow!("nvrtcCreateProgram failed: {e}"))?;

    let arch_flag = format!("--gpu-architecture={sm_arch}");
    let opts = [arch_flag.as_str()];

    let compile_res = unsafe { result::compile_program(prog, &opts) };
    if let Err(err) = compile_res {
        let log_str = unsafe { result::get_program_log(prog) }
            .ok()
            .and_then(|raw| unsafe { CStr::from_ptr(raw.as_ptr()) }.to_str().ok().map(str::to_owned))
            .unwrap_or_default();
        let _ = unsafe { result::destroy_program(prog) };
        bail!("NVRTC compile failed ({err}) for `{name}` with {opts:?}:\n{log_str}");
    }

    let mut cubin_size: usize = 0;
    let size_res = unsafe { sys::nvrtcGetCUBINSize(prog, &mut cubin_size as *mut usize) }.result();
    if let Err(err) = size_res {
        let _ = unsafe { result::destroy_program(prog) };
        bail!("nvrtcGetCUBINSize failed for `{name}`: {err}");
    }
    if cubin_size == 0 {
        let _ = unsafe { result::destroy_program(prog) };
        bail!("nvrtcGetCUBINSize returned 0 bytes for `{name}` ({sm_arch})");
    }

    let mut cubin = vec![0u8; cubin_size];
    let get_res = unsafe { sys::nvrtcGetCUBIN(prog, cubin.as_mut_ptr().cast()) }.result();
    let _ = unsafe { result::destroy_program(prog) };
    get_res.map_err(|e| anyhow::anyhow!("nvrtcGetCUBIN failed for `{name}`: {e}"))?;

    Ok(cubin)
}

fn nvrtc_arch_for(major: i32, minor: i32) -> Option<&'static str> {
    match (major, minor) {
        (12, 1) => Some("compute_121"),
        (12, 0) => Some("compute_120"),
        (10, 0) => Some("compute_100"),
        (9, 0) => Some("compute_90"),
        (8, 9) => Some("compute_89"),
        (8, 6) => Some("compute_86"),
        (8, 0) => Some("compute_80"),
        (7, 5) => Some("compute_75"),
        _ => None,
    }
}

/// Checks that CUDA Toolkit runtime DLLs (`cublas`, `nvrtc`) are discoverable before `cudarc`
/// attempts dynamic loading, returning a clear diagnostic instead of a panic if missing.
fn ensure_cuda_toolkit_dlls_available(info: &DeviceInfo) -> Result<()> {
    #[cfg(windows)]
    {
        use std::path::PathBuf;

        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
            let root = PathBuf::from(&cuda_path);
            search_dirs.push(root.join("bin").join("x64"));
            search_dirs.push(root.join("bin"));
        }
        // Fallback scan of standard NVIDIA CUDA Toolkit install root (picks newest version first,
        // helpful when CUDA was just installed without restarting the parent shell).
        let default_cuda_root = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(rd) = std::fs::read_dir(&default_cuda_root) {
            let mut versions: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            versions.sort();
            versions.reverse();
            for ver_dir in versions {
                search_dirs.push(ver_dir.join("bin").join("x64"));
                search_dirs.push(ver_dir.join("bin"));
            }
        }
        if let Ok(path_env) = std::env::var("PATH") {
            for entry in std::env::split_paths(&path_env) {
                search_dirs.push(entry);
            }
        }

        let found_dir = search_dirs.iter().find(|dir| {
            std::fs::read_dir(dir)
                .ok()
                .map(|rd| {
                    rd.filter_map(|e| e.ok()).any(|e| {
                        let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                        name.starts_with("cublas64") && name.ends_with(".dll")
                    })
                })
                .unwrap_or(false)
        });

        match found_dir {
            Some(dir) => {
                // Ensure CUDA 13's `bin\x64` (or `bin`) is on PATH for dynamic DLL loading
                if let Ok(path_env) = std::env::var("PATH") {
                    let already_in_path = std::env::split_paths(&path_env).any(|p| p == *dir);
                    if !already_in_path {
                        let mut paths: Vec<PathBuf> = vec![dir.clone()];
                        paths.extend(std::env::split_paths(&path_env));
                        if let Ok(joined) = std::env::join_paths(paths) {
                            // Safety: called during single-threaded GPU context initialization.
                            unsafe { std::env::set_var("PATH", joined) };
                        }
                    }
                }
            }
            None => {
                let cuda_path = std::env::var("CUDA_PATH").unwrap_or_else(|_| "<unset>".into());
                let total_gb = info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                bail!(
                    "CUDA Driver initialized GPU [{}]: {} (sm_{}{}, {:.2} GiB VRAM), \
                     but CUDA Toolkit runtime DLLs (cublas64_13.dll / nvrtc64_*.dll) were not found.\n\
                     CUDA_PATH is currently `{}`.\n\
                     Install NVIDIA CUDA Toolkit 13.1 (or add its `bin` / `bin\\x64` directory to PATH) and re-run `gpu-check`.",
                    info.ordinal,
                    info.name,
                    info.compute_major,
                    info.compute_minor,
                    total_gb,
                    cuda_path
                );
            }
        }
    }
    Ok(())
}

pub fn cpu_rmsnorm_f64(
    x: &[f32],
    weight: &[f32],
    rows: usize,
    hidden_dim: usize,
    eps: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * hidden_dim];
    for r in 0..rows {
        let base = r * hidden_dim;
        let mut sum_sq = 0.0f64;
        for i in 0..hidden_dim {
            let v = x[base + i] as f64;
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / hidden_dim as f64 + eps).sqrt();
        for i in 0..hidden_dim {
            out[base + i] = (x[base + i] as f64) * inv_rms * (weight[i] as f64);
        }
    }
    out
}

pub fn cpu_matmul_row_major_f64(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let aik = a[i * k + p] as f64;
            for j in 0..n {
                c[i * n + j] += aik * (b[p * n + j] as f64);
            }
        }
    }
    c
}
