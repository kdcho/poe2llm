// Native Rust + CUDA backward, training, BF16 mixed-precision, and AdamW kernels for poe2-engine.
// Compiled directly to native SASS CUBIN (e.g. sm_120 on RTX 5090) via NVRTC.
// Zero external CUDA headers required.

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;

__device__ __forceinline__ u16 f32_to_bf16_rn(float x) {
    u32 bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (u16)((bits >> 16) | 0x0040u); // quiet NaN
    }
    u32 lsb = (bits >> 16) & 1u;
    u32 bias = 0x7FFFu + lsb;
    return (u16)((bits + bias) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(u16 b) {
    return __uint_as_float(((u32)b) << 16);
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// 1. BF16 Conversion & Basic Elementwise Helpers
// ============================================================================

extern "C" __global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    u16* __restrict__ dst,
    u64 n
) {
    u64 idx4 = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 base = idx4 * 4;
    if (base + 3 < n) {
        float4 x = reinterpret_cast<const float4*>(src)[idx4];
        u16 b0 = f32_to_bf16_rn(x.x);
        u16 b1 = f32_to_bf16_rn(x.y);
        u16 b2 = f32_to_bf16_rn(x.z);
        u16 b3 = f32_to_bf16_rn(x.w);
        uint2 out4;
        out4.x = (u32)b0 | ((u32)b1 << 16);
        out4.y = (u32)b2 | ((u32)b3 << 16);
        reinterpret_cast<uint2*>(dst)[idx4] = out4;
    } else {
        for (u64 i = base; i < n && i < base + 4; ++i) {
            dst[i] = f32_to_bf16_rn(src[i]);
        }
    }
}

extern "C" __global__ void bf16_to_f32_kernel(
    const u16* __restrict__ src,
    float* __restrict__ dst,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

extern "C" __global__ void vec_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

extern "C" __global__ void vec_add_f32_out(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// ============================================================================
// 2. Embedding Forward & Backward (atomic scatter-add into dW_emb)
// ============================================================================

// Launch: gridDim = ((dim + 255) / 256, n_tokens, 1), blockDim = (256, 1, 1)
extern "C" __global__ void embed_fwd_f32(
    const float* __restrict__ weight,
    const int* __restrict__ token_ids,
    float* __restrict__ out,
    int n_tokens,
    int dim
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= dim || t >= n_tokens) return;
    int tok = token_ids[t];
    out[(u64)t * dim + d] = (tok >= 0) ? weight[(u64)tok * dim + d] : 0.0f;
}

// Launch: gridDim = ((dim + 255) / 256, n_tokens, 1), blockDim = (256, 1, 1)
extern "C" __global__ void embed_bwd_f32(
    const float* __restrict__ dout,
    const int* __restrict__ token_ids,
    float* __restrict__ dweight,
    int n_tokens,
    int dim
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= dim || t >= n_tokens) return;
    int tok = token_ids[t];
    if (tok >= 0) {
        atomicAdd(&dweight[(u64)tok * dim + d], dout[(u64)t * dim + d]);
    }
}

// ============================================================================
// 3. RMSNorm Forward (saving inv_rms) & Exact Backward (dx + dw)
// ============================================================================

// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void rmsnorm_fwd_save_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int dim,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (u64)row * dim;
    float* orow = out + (u64)row * dim;

    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i];
        local_sum += v * v;
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / (float)dim + eps);
    if (tid == 0) {
        inv_rms_out[row] = inv_rms;
    }
    for (int i = tid; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv_rms * weight[i];
    }
}

// Fused RMSNorm Forward + global amax(|out|) reduction for zero-extra-pass FP8 quantization!
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void rmsnorm_fwd_save_amax_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float* __restrict__ inv_rms_out,
    float* __restrict__ out_amax,
    int dim,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (u64)row * dim;
    float* orow = out + (u64)row * dim;

    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i];
        local_sum += v * v;
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / (float)dim + eps);
    if (tid == 0) {
        inv_rms_out[row] = inv_rms;
    }
    __syncthreads();

    float local_max = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float y = xr[i] * inv_rms * weight[i];
        orow[i] = y;
        local_max = fmaxf(local_max, fabsf(y));
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && smem[tid + off] > smem[tid]) {
            smem[tid] = smem[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(smem[0]));
    }
}

// Computes dx[row, d] for RMSNorm.
// dx[row, d] = inv_rms * (dy[row, d] * w[d] - (inv_rms^2 / dim) * x[row, d] * sum_j(dy[row, j] * w[j] * x[row, j]))
// If accumulate_dx != 0, adds into dx instead of overwriting.
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ inv_rms_buf,
    float* __restrict__ dx,
    int dim,
    int accumulate_dx
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* dyr = dy + (u64)row * dim;
    const float* xr  = x  + (u64)row * dim;
    float* dxr = dx + (u64)row * dim;
    float r = inv_rms_buf[row];

    float local_dot = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        local_dot += dyr[i] * weight[i] * xr[i];
    }
    smem[tid] = local_dot;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float coeff = (r * r / (float)dim) * smem[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        float g = r * (dyr[i] * weight[i] - coeff * xr[i]);
        if (accumulate_dx) {
            dxr[i] += g;
        } else {
            dxr[i] = g;
        }
    }
}

// Fused RMSNorm Backward dx + global amax(|dx_out|) reduction so subsequent FP8 dual-quantize skips amax!
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void rmsnorm_bwd_dx_amax_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ inv_rms_buf,
    float* __restrict__ dx,
    float* __restrict__ out_amax,
    int dim,
    int accumulate_dx
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* dyr = dy + (u64)row * dim;
    const float* xr  = x  + (u64)row * dim;
    float* dxr = dx + (u64)row * dim;
    float r = inv_rms_buf[row];

    float local_dot = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        local_dot += dyr[i] * weight[i] * xr[i];
    }
    smem[tid] = local_dot;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float coeff = (r * r / (float)dim) * smem[0];
    __syncthreads();

    float local_max = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float g = r * (dyr[i] * weight[i] - coeff * xr[i]);
        float val = accumulate_dx ? (dxr[i] + g) : g;
        dxr[i] = val;
        local_max = fmaxf(local_max, fabsf(val));
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && smem[tid + off] > smem[tid]) {
            smem[tid] = smem[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(smem[0]));
    }
}

// Accumulates dw[d] += sum_{row=0..n_rows-1} dy[row, d] * x[row, d] * inv_rms[row]
// Launch: gridDim.x = dim, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void rmsnorm_bwd_dw_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ inv_rms_buf,
    float* __restrict__ dw,
    int n_rows,
    int dim
) {
    extern __shared__ float smem[];
    int d = blockIdx.x;
    int tid = threadIdx.x;
    if (d >= dim) return;

    float acc = 0.0f;
    for (int row = tid; row < n_rows; row += blockDim.x) {
        u64 idx = (u64)row * dim + d;
        acc += dy[idx] * x[idx] * inv_rms_buf[row];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        dw[d] += smem[0];
    }
}

// ============================================================================
// 4. Batched [B, T, H, Hd] RoPE Forward (dir=+1) & Exact Backward (dir=-1)
// ============================================================================

// Launch: total = B * T * num_heads * (rope_dim / 2), blockDim = 256
extern "C" __global__ void rope_bth_dir_inplace_f32(
    float* __restrict__ x,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rope_dim,
    float rope_theta,
    int is_neox,
    float dir
) {
    int half = rope_dim / 2;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)batch_size * seq_len * num_heads * half;
    if (idx >= total) return;

    int i = (int)(idx % half);
    u64 rem = idx / half;
    int head = (int)(rem % num_heads);
    rem /= num_heads;
    int t = (int)(rem % seq_len);
    int b = (int)(rem / seq_len);

    float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
    float angle = (float)t * freq;
    float c = cosf(angle);
    float s = dir * sinf(angle);

    float* hptr = x + (((u64)b * seq_len + t) * num_heads + head) * head_dim;
    int idx0 = is_neox ? i : (2 * i);
    int idx1 = is_neox ? (i + half) : (2 * i + 1);

    float x0 = hptr[idx0];
    float x1 = hptr[idx1];
    hptr[idx0] = x0 * c - x1 * s;
    hptr[idx1] = x0 * s + x1 * c;
}

// ============================================================================
// 5. Causal GQA Attention Forward (saving LSE) & Exact FlashAttention-2 Backward
//    Layout: Q, O, dQ, dO: [B, T, H, Hd]; K, V, dK, dV: [B, T, KV, Hd];
//            LSE, D_buf: [B, H, T]
//    Supports any head_dim <= 256 with blockDim.x = 128.
// ============================================================================

// Launch: gridDim = (H, T, B), blockDim = (128, 1, 1), shared_mem = (head_dim + 128) * sizeof(float)
extern "C" __global__ void causal_gqa_attn_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    extern __shared__ float smem[];
    float* s_q   = smem;
    float* s_red = smem + head_dim;

    int qh = blockIdx.x;
    int t_q = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;

    int kv_group = num_q_heads / num_kv_heads;
    int kvh = qh / kv_group;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    const float* q_vec = q + ((u64)b * seq_len + t_q) * q_dim + qh * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_vec[d];
    }
    __syncthreads();

    float scale = rsqrtf((float)head_dim);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int d0 = tid;
    int d1 = tid + blockDim.x;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const float* k_batch = k + (u64)b * seq_len * kv_dim + kvh * head_dim;
    const float* v_batch = v + (u64)b * seq_len * kv_dim + kvh * head_dim;

    for (int j = 0; j <= t_q; ++j) {
        const float* k_vec = k_batch + (u64)j * kv_dim;
        float partial = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            partial += s_q[d] * k_vec[d];
        }
        s_red[tid] = partial;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        float score = s_red[0] * scale;

        float new_max = (score > m_max) ? score : m_max;
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        const float* v_vec = v_batch + (u64)j * kv_dim;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * v_vec[d0];
        if (d1 < head_dim) acc1 = acc1 * alpha + p * v_vec[d1];
        __syncthreads();
    }

    float inv_l = 1.0f / l_sum;
    float* out_vec = out + ((u64)b * seq_len + t_q) * q_dim + qh * head_dim;
    if (d0 < head_dim) out_vec[d0] = acc0 * inv_l;
    if (d1 < head_dim) out_vec[d1] = acc1 * inv_l;

    if (tid == 0) {
        lse[((u64)b * num_q_heads + qh) * seq_len + t_q] = m_max + logf(l_sum);
    }
}

// Precomputes D[b, qh, t] = dot(dO[b, t, qh], O[b, t, qh]) for FlashAttention-2 backward.
// Launch: gridDim = (H, T, B), blockDim = (128, 1, 1), shared_mem = 128 * sizeof(float)
extern "C" __global__ void causal_gqa_attn_bwd_d_f32(
    const float* __restrict__ dout,
    const float* __restrict__ out,
    float* __restrict__ d_buf,
    int seq_len,
    int num_q_heads,
    int head_dim
) {
    extern __shared__ float smem[];
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int q_dim = num_q_heads * head_dim;

    u64 off = ((u64)b * seq_len + t) * q_dim + qh * head_dim;
    const float* do_vec = dout + off;
    const float* o_vec  = out  + off;

    float partial = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        partial += do_vec[d] * o_vec[d];
    }
    smem[tid] = partial;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        d_buf[((u64)b * num_q_heads + qh) * seq_len + t] = smem[0];
    }
}

// Computes exact dQ[b, i, qh, :] (zero atomics!).
// Launch: gridDim = (H, T, B), blockDim = (128, 1, 1), shared_mem = (2 * head_dim + 128) * sizeof(float)
extern "C" __global__ void causal_gqa_attn_bwd_dq_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    float* __restrict__ dq,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    extern __shared__ float smem[];
    float* s_q   = smem;
    float* s_do  = smem + head_dim;
    float* s_red = smem + 2 * head_dim;

    int qh = blockIdx.x;
    int t_q = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;

    int kv_group = num_q_heads / num_kv_heads;
    int kvh = qh / kv_group;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    u64 q_off = ((u64)b * seq_len + t_q) * q_dim + qh * head_dim;
    const float* q_vec  = q    + q_off;
    const float* do_vec = dout + q_off;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d]  = q_vec[d];
        s_do[d] = do_vec[d];
    }
    __syncthreads();

    float scale = rsqrtf((float)head_dim);
    u64 stat_idx = ((u64)b * num_q_heads + qh) * seq_len + t_q;
    float lse_i = lse[stat_idx];
    float d_i   = d_buf[stat_idx];

    float dq0 = 0.0f;
    float dq1 = 0.0f;
    int d0 = tid;
    int d1 = tid + blockDim.x;

    const float* k_batch = k + (u64)b * seq_len * kv_dim + kvh * head_dim;
    const float* v_batch = v + (u64)b * seq_len * kv_dim + kvh * head_dim;

    for (int j = 0; j <= t_q; ++j) {
        const float* k_vec = k_batch + (u64)j * kv_dim;
        const float* v_vec = v_batch + (u64)j * kv_dim;

        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot_qk  += s_q[d]  * k_vec[d];
            dot_dov += s_do[d] * v_vec[d];
        }

        s_red[tid] = dot_qk;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        float s_ij = s_red[0] * scale;
        __syncthreads();

        s_red[tid] = dot_dov;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        float dp_ij = s_red[0];
        __syncthreads();

        float p_ij = expf(s_ij - lse_i);
        float ds_ij = p_ij * (dp_ij - d_i) * scale;

        if (d0 < head_dim) dq0 += ds_ij * k_vec[d0];
        if (d1 < head_dim) dq1 += ds_ij * k_vec[d1];
    }

    float* dq_vec = dq + q_off;
    if (d0 < head_dim) dq_vec[d0] = dq0;
    if (d1 < head_dim) dq_vec[d1] = dq1;
}

// Computes exact dK[b, j, kvh, :] and dV[b, j, kvh, :] across all grouped Q heads (zero atomics!).
// Launch: gridDim = (KV, T, B), blockDim = (128, 1, 1), shared_mem = (2 * head_dim + 128) * sizeof(float)
extern "C" __global__ void causal_gqa_attn_bwd_dkv_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    extern __shared__ float smem[];
    float* s_k   = smem;
    float* s_v   = smem + head_dim;
    float* s_red = smem + 2 * head_dim;

    int kvh = blockIdx.x;
    int j = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;

    int kv_group = num_q_heads / num_kv_heads;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    u64 kv_off = ((u64)b * seq_len + j) * kv_dim + kvh * head_dim;
    const float* k_vec = k + kv_off;
    const float* v_vec = v + kv_off;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_k[d] = k_vec[d];
        s_v[d] = v_vec[d];
    }
    __syncthreads();

    float scale = rsqrtf((float)head_dim);
    float dk0 = 0.0f, dk1 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f;
    int d0 = tid;
    int d1 = tid + blockDim.x;

    int qh_start = kvh * kv_group;
    int qh_end   = qh_start + kv_group;

    for (int qh = qh_start; qh < qh_end; ++qh) {
        const float* lse_h = lse   + ((u64)b * num_q_heads + qh) * seq_len;
        const float* d_h   = d_buf + ((u64)b * num_q_heads + qh) * seq_len;

        for (int i = j; i < seq_len; ++i) {
            u64 q_off = ((u64)b * seq_len + i) * q_dim + qh * head_dim;
            const float* q_vec  = q    + q_off;
            const float* do_vec = dout + q_off;

            float dot_qk = 0.0f;
            float dot_dov = 0.0f;
            for (int d = tid; d < head_dim; d += blockDim.x) {
                dot_qk  += q_vec[d]  * s_k[d];
                dot_dov += do_vec[d] * s_v[d];
            }

            s_red[tid] = dot_qk;
            __syncthreads();
            for (int off = blockDim.x / 2; off > 0; off >>= 1) {
                if (tid < off) s_red[tid] += s_red[tid + off];
                __syncthreads();
            }
            float s_ij = s_red[0] * scale;
            __syncthreads();

            s_red[tid] = dot_dov;
            __syncthreads();
            for (int off = blockDim.x / 2; off > 0; off >>= 1) {
                if (tid < off) s_red[tid] += s_red[tid + off];
                __syncthreads();
            }
            float dp_ij = s_red[0];
            __syncthreads();

            float p_ij = expf(s_ij - lse_h[i]);
            float ds_ij = p_ij * (dp_ij - d_h[i]) * scale;

            if (d0 < head_dim) {
                dv0 += p_ij  * do_vec[d0];
                dk0 += ds_ij * q_vec[d0];
            }
            if (d1 < head_dim) {
                dv1 += p_ij  * do_vec[d1];
                dk1 += ds_ij * q_vec[d1];
            }
        }
    }

    float* dk_vec = dk + kv_off;
    float* dv_vec = dv + kv_off;
    if (d0 < head_dim) {
        dk_vec[d0] = dk0;
        dv_vec[d0] = dv0;
    }
    if (d1 < head_dim) {
        dk_vec[d1] = dk1;
        dv_vec[d1] = dv1;
    }
}

// ============================================================================
// 5b. Subwarp-8 Tiled FlashAttention-2 Causal GQA Kernels (HEAD_DIM == 64)
//     16 subwarps of 8 threads (128 threads = 16 rows/block), 8 floats/thread in registers,
//     3-step lockstep warp shuffles, float4-vectorized 16 KB smem tiles, fast __expf().
// ============================================================================

// Launch: gridDim = (H, (T + 15) / 16, B), blockDim = (128, 1, 1)
extern "C" __global__ void causal_gqa_attn_fwd_hd64_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    int seq_len,
    int num_q_heads,
    int num_kv_heads
) {
    __shared__ float s_k[32][64];
    __shared__ float s_v[32][64];

    int qh = blockIdx.x;
    int t_base = blockIdx.y * 16;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int sub = tid >> 3;        // 0..15 (16 query rows per block)
    int lane = tid & 7;        // 0..7  (8 floats per thread)
    int warp_id = tid >> 5;    // 0..3
    int t_q = t_base + sub;
    bool valid_q = (t_q < seq_len);

    int kv_group = num_q_heads / num_kv_heads;
    int kvh = qh / kv_group;
    int q_dim = num_q_heads * 64;
    int kv_dim = num_kv_heads * 64;

    float qr[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        qr[c] = 0.0f;
        acc[c] = 0.0f;
    }
    if (valid_q) {
        const float* q_vec = q + ((u64)b * seq_len + t_q) * q_dim + qh * 64;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            qr[c] = q_vec[lane + c * 8];
        }
    }

    const float scale = 0.125f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    int max_k_block = t_base + 15;
    if (max_k_block >= seq_len) max_k_block = seq_len - 1;
    int max_k_warp = t_base + warp_id * 4 + 3;
    if (max_k_warp >= seq_len) max_k_warp = seq_len - 1;

    const float* k_batch = k + (u64)b * seq_len * kv_dim + kvh * 64;
    const float* v_batch = v + (u64)b * seq_len * kv_dim + kvh * 64;

    int ld_row0 = tid >> 4;        // 0..7 (8 rows per step)
    int ld_col  = (tid & 15) * 4;  // 0, 4, .., 60 (float4 aligned!)

    for (int j0 = 0; j0 <= max_k_block; j0 += 32) {
        int tile_len = max_k_block - j0 + 1;
        if (tile_len > 32) tile_len = 32;

        for (int r = ld_row0; r < tile_len; r += 8) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_batch + (u64)(j0 + r) * kv_dim + ld_col);
            const float4 vv4 = *reinterpret_cast<const float4*>(v_batch + (u64)(j0 + r) * kv_dim + ld_col);
            *reinterpret_cast<float4*>(&s_k[r][ld_col]) = kv4;
            *reinterpret_cast<float4*>(&s_v[r][ld_col]) = vv4;
        }
        __syncthreads();

        int warp_end = max_k_warp - j0 + 1;
        if (warp_end > tile_len) warp_end = tile_len;
        if (warp_end > 0) {
            for (int r = 0; r < warp_end; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    dot = fmaf(qr[c], s_k[r][lane + c * 8], dot);
                }
                float score = subwarp8_sum(dot) * scale;
                if (valid_q && (j0 + r <= t_q)) {
                    float new_max = (score > m_max) ? score : m_max;
                    float alpha = __expf(m_max - new_max);
                    float p = __expf(score - new_max);
                    l_sum = fmaf(l_sum, alpha, p);
                    m_max = new_max;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        acc[c] = fmaf(acc[c], alpha, p * s_v[r][lane + c * 8]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = 1.0f / l_sum;
        float* out_vec = out + ((u64)b * seq_len + t_q) * q_dim + qh * 64;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            out_vec[lane + c * 8] = acc[c] * inv_l;
        }
        if (lane == 0) {
            lse[((u64)b * num_q_heads + qh) * seq_len + t_q] = m_max + __logf(l_sum);
        }
    }
}

// Launch: gridDim = (H, (T + 15) / 16, B), blockDim = (128, 1, 1)
extern "C" __global__ void causal_gqa_attn_bwd_d_hd64_f32(
    const float* __restrict__ dout,
    const float* __restrict__ out,
    float* __restrict__ d_buf,
    int seq_len,
    int num_q_heads
) {
    int qh = blockIdx.x;
    int t = blockIdx.y * 16 + (threadIdx.x >> 3);
    int b = blockIdx.z;
    int lane = threadIdx.x & 7;
    bool valid = (t < seq_len);

    float dot = 0.0f;
    if (valid) {
        u64 off = ((u64)b * seq_len + t) * (num_q_heads * 64) + qh * 64;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dot = fmaf(dout[off + lane + c * 8], out[off + lane + c * 8], dot);
        }
    }
    float sum = subwarp8_sum(dot);
    if (valid && lane == 0) {
        d_buf[((u64)b * num_q_heads + qh) * seq_len + t] = sum;
    }
}

// Launch: gridDim = (H, (T + 15) / 16, B), blockDim = (128, 1, 1)
extern "C" __global__ void causal_gqa_attn_bwd_dq_hd64_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    float* __restrict__ dq,
    int seq_len,
    int num_q_heads,
    int num_kv_heads
) {
    __shared__ float s_k[32][64];
    __shared__ float s_v[32][64];

    int qh = blockIdx.x;
    int t_base = blockIdx.y * 16;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int sub = tid >> 3;
    int lane = tid & 7;
    int warp_id = tid >> 5;
    int t_q = t_base + sub;
    bool valid_q = (t_q < seq_len);

    int kv_group = num_q_heads / num_kv_heads;
    int kvh = qh / kv_group;
    int q_dim = num_q_heads * 64;
    int kv_dim = num_kv_heads * 64;

    float qr[8], dor[8], dqr[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        qr[c] = 0.0f;
        dor[c] = 0.0f;
        dqr[c] = 0.0f;
    }
    float lse_i = 0.0f, d_i = 0.0f;
    u64 q_off = 0;
    if (valid_q) {
        q_off = ((u64)b * seq_len + t_q) * q_dim + qh * 64;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            qr[c]  = q[q_off + lane + c * 8];
            dor[c] = dout[q_off + lane + c * 8];
        }
        u64 stat_idx = ((u64)b * num_q_heads + qh) * seq_len + t_q;
        lse_i = lse[stat_idx];
        d_i   = d_buf[stat_idx];
    }

    const float scale = 0.125f;
    int max_k_block = t_base + 15;
    if (max_k_block >= seq_len) max_k_block = seq_len - 1;
    int max_k_warp = t_base + warp_id * 4 + 3;
    if (max_k_warp >= seq_len) max_k_warp = seq_len - 1;

    const float* k_batch = k + (u64)b * seq_len * kv_dim + kvh * 64;
    const float* v_batch = v + (u64)b * seq_len * kv_dim + kvh * 64;
    int ld_row0 = tid >> 4;
    int ld_col  = (tid & 15) * 4;

    for (int j0 = 0; j0 <= max_k_block; j0 += 32) {
        int tile_len = max_k_block - j0 + 1;
        if (tile_len > 32) tile_len = 32;

        for (int r = ld_row0; r < tile_len; r += 8) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_batch + (u64)(j0 + r) * kv_dim + ld_col);
            const float4 vv4 = *reinterpret_cast<const float4*>(v_batch + (u64)(j0 + r) * kv_dim + ld_col);
            *reinterpret_cast<float4*>(&s_k[r][ld_col]) = kv4;
            *reinterpret_cast<float4*>(&s_v[r][ld_col]) = vv4;
        }
        __syncthreads();

        int warp_end = max_k_warp - j0 + 1;
        if (warp_end > tile_len) warp_end = tile_len;
        if (warp_end > 0) {
            for (int r = 0; r < warp_end; ++r) {
                float dot_qk = 0.0f, dot_dov = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int idx = lane + c * 8;
                    dot_qk  = fmaf(qr[c],  s_k[r][idx], dot_qk);
                    dot_dov = fmaf(dor[c], s_v[r][idx], dot_dov);
                }
                float s_ij  = subwarp8_sum(dot_qk) * scale;
                float dp_ij = subwarp8_sum(dot_dov);
                if (valid_q && (j0 + r <= t_q)) {
                    float ds_ij = __expf(s_ij - lse_i) * (dp_ij - d_i) * scale;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        dqr[c] = fmaf(ds_ij, s_k[r][lane + c * 8], dqr[c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dq[q_off + lane + c * 8] = dqr[c];
        }
    }
}

// Launch: gridDim = (KV, (T + 15) / 16, B), blockDim = (128, 1, 1)
extern "C" __global__ void causal_gqa_attn_bwd_dkv_hd64_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int seq_len,
    int num_q_heads,
    int num_kv_heads
) {
    __shared__ float s_q[32][64];
    __shared__ float s_do[32][64];
    __shared__ float s_lse[32];
    __shared__ float s_d[32];

    int kvh = blockIdx.x;
    int j_base = blockIdx.y * 16;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int sub = tid >> 3;
    int lane = tid & 7;
    int warp_id = tid >> 5;
    int j = j_base + sub;
    bool valid_j = (j < seq_len);
    int min_j_warp = j_base + warp_id * 4;

    int kv_group = num_q_heads / num_kv_heads;
    int q_dim = num_q_heads * 64;
    int kv_dim = num_kv_heads * 64;

    float kr[8], vr[8], dkr[8], dvr[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        kr[c] = 0.0f;
        vr[c] = 0.0f;
        dkr[c] = 0.0f;
        dvr[c] = 0.0f;
    }
    u64 kv_off = 0;
    if (valid_j) {
        kv_off = ((u64)b * seq_len + j) * kv_dim + kvh * 64;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            kr[c] = k[kv_off + lane + c * 8];
            vr[c] = v[kv_off + lane + c * 8];
        }
    }

    const float scale = 0.125f;
    int qh_start = kvh * kv_group;
    int qh_end   = qh_start + kv_group;
    int ld_row0 = tid >> 4;
    int ld_col  = (tid & 15) * 4;

    for (int qh = qh_start; qh < qh_end; ++qh) {
        const float* q_batch  = q    + (u64)b * seq_len * q_dim + qh * 64;
        const float* do_batch = dout + (u64)b * seq_len * q_dim + qh * 64;
        const float* lse_h    = lse   + ((u64)b * num_q_heads + qh) * seq_len;
        const float* d_h      = d_buf + ((u64)b * num_q_heads + qh) * seq_len;

        for (int i0 = j_base; i0 < seq_len; i0 += 32) {
            int tile_len = seq_len - i0;
            if (tile_len > 32) tile_len = 32;

            for (int r = ld_row0; r < tile_len; r += 8) {
                const float4 qv4  = *reinterpret_cast<const float4*>(q_batch  + (u64)(i0 + r) * q_dim + ld_col);
                const float4 dov4 = *reinterpret_cast<const float4*>(do_batch + (u64)(i0 + r) * q_dim + ld_col);
                *reinterpret_cast<float4*>(&s_q[r][ld_col])  = qv4;
                *reinterpret_cast<float4*>(&s_do[r][ld_col]) = dov4;
            }
            if (tid < tile_len) {
                s_lse[tid] = lse_h[i0 + tid];
                s_d[tid]   = d_h[i0 + tid];
            }
            __syncthreads();

            int r_start = (min_j_warp > i0) ? (min_j_warp - i0) : 0;
            for (int r = r_start; r < tile_len; ++r) {
                float dot_qk = 0.0f, dot_dov = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int idx = lane + c * 8;
                    dot_qk  = fmaf(s_q[r][idx],  kr[c], dot_qk);
                    dot_dov = fmaf(s_do[r][idx], vr[c], dot_dov);
                }
                float s_ij  = subwarp8_sum(dot_qk) * scale;
                float dp_ij = subwarp8_sum(dot_dov);
                if (valid_j && (i0 + r >= j)) {
                    float p_ij  = __expf(s_ij - s_lse[r]);
                    float ds_ij = p_ij * (dp_ij - s_d[r]) * scale;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        int idx = lane + c * 8;
                        dvr[c] = fmaf(p_ij,  s_do[r][idx], dvr[c]);
                        dkr[c] = fmaf(ds_ij, s_q[r][idx],  dkr[c]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (valid_j) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dk[kv_off + lane + c * 8] = dkr[c];
            dv[kv_off + lane + c * 8] = dvr[c];
        }
    }
}

// ============================================================================
// 6. SwiGLU Forward (out-of-place) & Exact Backward
// ============================================================================

extern "C" __global__ void swiglu_fwd_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = (g * sig) * up[i];
    }
}

extern "C" __global__ void swiglu_bwd_f32(
    const float* __restrict__ dout,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        float dy = dout[i];
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dup[i]   = dy * silu;
        dgate[i] = dy * u * dsilu;
    }
}

// Vectorized float4 SwiGLU Forward + global amax(|out|) reduction (eliminates 2 full-tensor amax scans!)
// Launch: gridDim.x <= 1024, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void swiglu_fwd_amax_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    float* __restrict__ out_amax,
    u64 n
) {
    extern __shared__ float smem[];
    u32 tid = threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 vec_n = n >> 2;
    float local_max = 0.0f;

    auto silu_mul = [](float g, float u) -> float {
        return (g / (1.0f + expf(-g))) * u;
    };

    for (u64 i4 = (u64)blockIdx.x * blockDim.x + tid; i4 < vec_n; i4 += stride) {
        float4 gv = reinterpret_cast<const float4*>(gate)[i4];
        float4 uv = reinterpret_cast<const float4*>(up)[i4];
        float4 ov;
        ov.x = silu_mul(gv.x, uv.x);
        ov.y = silu_mul(gv.y, uv.y);
        ov.z = silu_mul(gv.z, uv.z);
        ov.w = silu_mul(gv.w, uv.w);
        reinterpret_cast<float4*>(out)[i4] = ov;
        float m0 = fmaxf(fabsf(ov.x), fabsf(ov.y));
        float m1 = fmaxf(fabsf(ov.z), fabsf(ov.w));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }
    if (blockIdx.x == 0) {
        for (u64 i = (vec_n << 2) + tid; i < n; i += blockDim.x) {
            float y = silu_mul(gate[i], up[i]);
            out[i] = y;
            local_max = fmaxf(local_max, fabsf(y));
        }
    }

    smem[tid] = local_max;
    __syncthreads();
    for (u32 off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && smem[tid + off] > smem[tid]) {
            smem[tid] = smem[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(smem[0]));
    }
}

// Vectorized float4 SwiGLU Backward + dual global amax(|dgate|), amax(|dup|) reduction!
// Launch: gridDim.x <= 1024, blockDim.x = 256, shared_mem = 2 * 256 * sizeof(float)
extern "C" __global__ void swiglu_bwd_amax_f32(
    const float* __restrict__ dout,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    float* __restrict__ amax_dgate,
    float* __restrict__ amax_dup,
    u64 n
) {
    extern __shared__ float smem[];
    float* s_dg = smem;
    float* s_du = smem + blockDim.x;
    u32 tid = threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 vec_n = n >> 2;
    float max_dg = 0.0f;
    float max_du = 0.0f;

    auto step1 = [](float dy, float g, float u, float& dg, float& du) {
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        du = dy * silu;
        dg = dy * u * dsilu;
    };

    for (u64 i4 = (u64)blockIdx.x * blockDim.x + tid; i4 < vec_n; i4 += stride) {
        float4 dyv = reinterpret_cast<const float4*>(dout)[i4];
        float4 gv  = reinterpret_cast<const float4*>(gate)[i4];
        float4 uv  = reinterpret_cast<const float4*>(up)[i4];
        float4 dgv, duv;
        step1(dyv.x, gv.x, uv.x, dgv.x, duv.x);
        step1(dyv.y, gv.y, uv.y, dgv.y, duv.y);
        step1(dyv.z, gv.z, uv.z, dgv.z, duv.z);
        step1(dyv.w, gv.w, uv.w, dgv.w, duv.w);
        reinterpret_cast<float4*>(dgate)[i4] = dgv;
        reinterpret_cast<float4*>(dup)[i4]   = duv;
        max_dg = fmaxf(max_dg, fmaxf(fmaxf(fabsf(dgv.x), fabsf(dgv.y)), fmaxf(fabsf(dgv.z), fabsf(dgv.w))));
        max_du = fmaxf(max_du, fmaxf(fmaxf(fabsf(duv.x), fabsf(duv.y)), fmaxf(fabsf(duv.z), fabsf(duv.w))));
    }
    if (blockIdx.x == 0) {
        for (u64 i = (vec_n << 2) + tid; i < n; i += blockDim.x) {
            float dg, du;
            step1(dout[i], gate[i], up[i], dg, du);
            dgate[i] = dg;
            dup[i] = du;
            max_dg = fmaxf(max_dg, fabsf(dg));
            max_du = fmaxf(max_du, fabsf(du));
        }
    }

    s_dg[tid] = max_dg;
    s_du[tid] = max_du;
    __syncthreads();
    for (u32 off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_dg[tid + off] > s_dg[tid]) s_dg[tid] = s_dg[tid + off];
            if (s_du[tid + off] > s_du[tid]) s_du[tid] = s_du[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(reinterpret_cast<int*>(amax_dgate), __float_as_int(s_dg[0]));
        atomicMax(reinterpret_cast<int*>(amax_dup),   __float_as_int(s_du[0]));
    }
}

// ============================================================================
// 7. Fused Numerically-Stable Cross-Entropy Forward + Backward (In-Place)
//    Ignores target < 0 (e.g. -100 for padding or SFT prompt masking).
//    Overwrites `logits[row, :]` with `dlogits[row, :] = (softmax - 1_target) * inv_valid`.
//    Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 256 * sizeof(float)
// ============================================================================

extern "C" __global__ void cross_entropy_fwd_bwd_inplace_f32(
    float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    int vocab_size,
    float inv_valid
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float* row_logits = logits + (u64)row * (u64)vocab_size;

    int tgt = targets[row];
    if (tgt < 0 || tgt >= vocab_size) {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            row_logits[v] = 0.0f;
        }
        return;
    }

    // Pass 1: max logit
    float local_max = -1e30f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float val = row_logits[v];
        if (val > local_max) local_max = val;
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && smem[tid + off] > smem[tid]) {
            smem[tid] = smem[tid + off];
        }
        __syncthreads();
    }
    float max_val = smem[0];

    // Pass 2: sum exp(x - max)
    float local_sum = 0.0f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        local_sum += expf(row_logits[v] - max_val);
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    float sum_exp = smem[0];
    float inv_sum = 1.0f / sum_exp;

    if (tid == 0) {
        float tgt_logit = row_logits[tgt];
        float row_loss = (max_val + logf(sum_exp)) - tgt_logit;
        atomicAdd(losses, row_loss);
    }
    __syncthreads();

    // Pass 3: overwrite logits with dlogits = (softmax - 1_{v==tgt}) * inv_valid
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float p = expf(row_logits[v] - max_val) * inv_sum;
        float g = (v == tgt) ? (p - 1.0f) : p;
        row_logits[v] = g * inv_valid;
    }
}

// Fast 2-pass Online-Softmax float4 Cross-Entropy Forward + Backward writing dlogits directly to BF16!
// Eliminates FP32 dlogits writeback AND the separate [N, V] f32->bf16 cast (~65% less LM-head memory traffic).
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 2 * 256 * sizeof(float)
extern "C" __global__ void cross_entropy_fwd_bwd_to_bf16_f32(
    const float* __restrict__ logits,
    u16* __restrict__ dlogits_bf16,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    int vocab_size,
    float inv_valid
) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + blockDim.x;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_logits = logits + (u64)row * (u64)vocab_size;
    u16* row_out = dlogits_bf16 + (u64)row * (u64)vocab_size;

    int tgt = targets[row];
    bool aligned4 = ((vocab_size & 3) == 0);
    int vec_n = vocab_size >> 2;

    if (tgt < 0 || tgt >= vocab_size) {
        if (aligned4) {
            uint2 z = make_uint2(0u, 0u);
            for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
                reinterpret_cast<uint2*>(row_out)[v4] = z;
            }
        } else {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                row_out[v] = 0u;
            }
        }
        return;
    }

    // Pass 1: 1-pass Online Softmax (float4 vectorized)
    float m = -1e30f;
    float d = 0.0f;
    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float mx = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
            float mn = fmaxf(m, mx);
            d = d * __expf(m - mn)
              + __expf(x.x - mn)
              + __expf(x.y - mn)
              + __expf(x.z - mn)
              + __expf(x.w - mn);
            m = mn;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float x = row_logits[v];
            float mn = fmaxf(m, x);
            d = d * __expf(m - mn) + __expf(x - mn);
            m = mn;
        }
    }

    s_max[tid] = m;
    s_sum[tid] = d;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid], d1 = s_sum[tid];
            float m2 = s_max[tid + off], d2 = s_sum[tid + off];
            float mn = fmaxf(m1, m2);
            s_max[tid] = mn;
            s_sum[tid] = d1 * __expf(m1 - mn) + d2 * __expf(m2 - mn);
        }
        __syncthreads();
    }

    float max_val = s_max[0];
    float sum_exp = s_sum[0];
    float inv_sum = 1.0f / sum_exp;

    if (tid == 0) {
        float row_loss = (max_val + logf(sum_exp)) - row_logits[tgt];
        atomicAdd(losses, row_loss);
    }

    // Pass 2: write BF16 dlogits directly via packed uint2 stores
    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            int base = v4 << 2;
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float g0 = (__expf(x.x - max_val) * inv_sum - ((base     == tgt) ? 1.0f : 0.0f)) * inv_valid;
            float g1 = (__expf(x.y - max_val) * inv_sum - ((base + 1 == tgt) ? 1.0f : 0.0f)) * inv_valid;
            float g2 = (__expf(x.z - max_val) * inv_sum - ((base + 2 == tgt) ? 1.0f : 0.0f)) * inv_valid;
            float g3 = (__expf(x.w - max_val) * inv_sum - ((base + 3 == tgt) ? 1.0f : 0.0f)) * inv_valid;
            u16 b0 = f32_to_bf16_rn(g0);
            u16 b1 = f32_to_bf16_rn(g1);
            u16 b2 = f32_to_bf16_rn(g2);
            u16 b3 = f32_to_bf16_rn(g3);
            uint2 out4;
            out4.x = (u32)b0 | ((u32)b1 << 16);
            out4.y = (u32)b2 | ((u32)b3 << 16);
            reinterpret_cast<uint2*>(row_out)[v4] = out4;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float p = __expf(row_logits[v] - max_val) * inv_sum;
            float g = ((v == tgt) ? (p - 1.0f) : p) * inv_valid;
            row_out[v] = f32_to_bf16_rn(g);
        }
    }
}

// Identical to cross_entropy_fwd_bwd_to_bf16_f32, but reads `inv_valid = inv_valid_ptr[0]`
// from device memory so CUDA Graphs can replay across batches with variable valid_count (e.g. SFT)!
extern "C" __global__ void cross_entropy_fwd_bwd_to_bf16_devscale_f32(
    const float* __restrict__ logits,
    u16* __restrict__ dlogits_bf16,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    int vocab_size,
    const float* __restrict__ inv_valid_ptr
) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + blockDim.x;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_logits = logits + (u64)row * (u64)vocab_size;
    u16* row_out = dlogits_bf16 + (u64)row * (u64)vocab_size;

    int tgt = targets[row];
    bool aligned4 = ((vocab_size & 3) == 0);
    int vec_n = vocab_size >> 2;

    if (tgt < 0 || tgt >= vocab_size) {
        if (aligned4) {
            uint2 z = make_uint2(0u, 0u);
            for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
                reinterpret_cast<uint2*>(row_out)[v4] = z;
            }
        } else {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                row_out[v] = 0u;
            }
        }
        return;
    }

    float inv_valid = inv_valid_ptr[0];
    float m = -1e30f;
    float d = 0.0f;
    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float mx = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
            float mn = fmaxf(m, mx);
            d = d * __expf(m - mn)
              + __expf(x.x - mn)
              + __expf(x.y - mn)
              + __expf(x.z - mn)
              + __expf(x.w - mn);
            m = mn;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float x = row_logits[v];
            float mn = fmaxf(m, x);
            d = d * __expf(m - mn) + __expf(x - mn);
            m = mn;
        }
    }

    s_max[tid] = m;
    s_sum[tid] = d;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid], d1 = s_sum[tid];
            float m2 = s_max[tid + off], d2 = s_sum[tid + off];
            float mn = fmaxf(m1, m2);
            s_max[tid] = mn;
            s_sum[tid] = d1 * __expf(m1 - mn) + d2 * __expf(m2 - mn);
        }
        __syncthreads();
    }

    float max_val = s_max[0];
    float sum_exp = s_sum[0];
    float inv_sum = 1.0f / sum_exp;

    if (tid == 0) {
        float row_loss = (max_val + logf(sum_exp)) - row_logits[tgt];
        atomicAdd(losses, row_loss);
    }

    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            int base = v4 << 2;
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float g0 = (__expf(x.x - max_val) * inv_sum - ((base     == tgt) ? 1.0f : 0.0f)) * inv_valid;
            float g1 = (__expf(x.y - max_val) * inv_sum - ((base + 1 == tgt) ? 1.0f : 0.0f)) * inv_valid;
            float g2 = (__expf(x.z - max_val) * inv_sum - ((base + 2 == tgt) ? 1.0f : 0.0f)) * inv_valid;
            float g3 = (__expf(x.w - max_val) * inv_sum - ((base + 3 == tgt) ? 1.0f : 0.0f)) * inv_valid;
            u16 b0 = f32_to_bf16_rn(g0);
            u16 b1 = f32_to_bf16_rn(g1);
            u16 b2 = f32_to_bf16_rn(g2);
            u16 b3 = f32_to_bf16_rn(g3);
            uint2 out4;
            out4.x = (u32)b0 | ((u32)b1 << 16);
            out4.y = (u32)b2 | ((u32)b3 << 16);
            reinterpret_cast<uint2*>(row_out)[v4] = out4;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float p = __expf(row_logits[v] - max_val) * inv_sum;
            float g = ((v == tgt) ? (p - 1.0f) : p) * inv_valid;
            row_out[v] = f32_to_bf16_rn(g);
        }
    }
}

// ============================================================================
// 7b. GRPO + RLVR Kernels (Exact Per-Token Log-Probs & Advantage+KL Weighted CE)
// ============================================================================

// Computes exact per-token log pi(target | context) for reference policy snapshotting.
// Writes 0.0f for masked rows (target < 0).
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 2 * 256 * sizeof(float)
extern "C" __global__ void token_logprobs_f32(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out_logprobs,
    int vocab_size
) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + blockDim.x;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int tgt = targets[row];
    if (tgt < 0 || tgt >= vocab_size) {
        if (tid == 0) out_logprobs[row] = 0.0f;
        return;
    }

    const float* row_logits = logits + (u64)row * (u64)vocab_size;
    bool aligned4 = ((vocab_size & 3) == 0);
    int vec_n = vocab_size >> 2;

    float m = -1e30f;
    float d = 0.0f;
    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float mx = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
            float mn = fmaxf(m, mx);
            d = d * __expf(m - mn)
              + __expf(x.x - mn)
              + __expf(x.y - mn)
              + __expf(x.z - mn)
              + __expf(x.w - mn);
            m = mn;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float x = row_logits[v];
            float mn = fmaxf(m, x);
            d = d * __expf(m - mn) + __expf(x - mn);
            m = mn;
        }
    }

    s_max[tid] = m;
    s_sum[tid] = d;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid], d1 = s_sum[tid];
            float m2 = s_max[tid + off], d2 = s_sum[tid + off];
            float mn = fmaxf(m1, m2);
            s_max[tid] = mn;
            s_sum[tid] = d1 * __expf(m1 - mn) + d2 * __expf(m2 - mn);
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lse = s_max[0] + logf(s_sum[0]);
        out_logprobs[row] = row_logits[tgt] - lse;
    }
}

// Exact GRPO + Schulman KL objective forward/backward (FP32 in-place, for exact finite-diff checks).
// Objective per supervised token: L = -A_row * log pi(y) + kl_beta * (exp(ref_lp - lp) - (ref_lp - lp) - 1).
// Accumulates [sum_obj, sum_kl] into `stats[0..2]`.
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 2 * 256 * sizeof(float)
extern "C" __global__ void grpo_weighted_ce_fwd_bwd_inplace_f32(
    float* __restrict__ logits,
    const int* __restrict__ targets,
    const float* __restrict__ advantages,
    const float* __restrict__ ref_logprobs,
    float* __restrict__ stats,
    int vocab_size,
    float kl_beta,
    float inv_valid
) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + blockDim.x;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    float* row_logits = logits + (u64)row * (u64)vocab_size;

    int tgt = targets[row];
    if (tgt < 0 || tgt >= vocab_size) {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            row_logits[v] = 0.0f;
        }
        return;
    }

    float m = -1e30f;
    float d = 0.0f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float x = row_logits[v];
        float mn = fmaxf(m, x);
        d = d * expf(m - mn) + expf(x - mn);
        m = mn;
    }
    s_max[tid] = m;
    s_sum[tid] = d;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid], d1 = s_sum[tid];
            float m2 = s_max[tid + off], d2 = s_sum[tid + off];
            float mn = fmaxf(m1, m2);
            s_max[tid] = mn;
            s_sum[tid] = d1 * expf(m1 - mn) + d2 * expf(m2 - mn);
        }
        __syncthreads();
    }

    float max_val = s_max[0];
    float sum_exp = s_sum[0];
    float inv_sum = 1.0f / sum_exp;
    float lp = row_logits[tgt] - (max_val + logf(sum_exp));
    float adv = advantages[row];
    float ref_lp = ref_logprobs[row];
    float log_ratio = fminf(fmaxf(ref_lp - lp, -5.0f), 5.0f);
    float exp_ratio = expf(log_ratio);
    float kl = exp_ratio - log_ratio - 1.0f;
    float eff_w = (adv + kl_beta * (exp_ratio - 1.0f)) * inv_valid;

    if (tid == 0) {
        atomicAdd(&stats[0], (-adv * lp) + kl_beta * kl);
        atomicAdd(&stats[1], kl);
    }
    __syncthreads();

    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float p = expf(row_logits[v] - max_val) * inv_sum;
        float g = (v == tgt) ? (p - 1.0f) : p;
        row_logits[v] = g * eff_w;
    }
}

// Fast 2-pass float4 Online-Softmax GRPO + Schulman KL writing dlogits directly to BF16!
// Launch: gridDim.x = n_rows, blockDim.x = 256, shared_mem = 2 * 256 * sizeof(float)
extern "C" __global__ void grpo_weighted_ce_fwd_bwd_to_bf16_f32(
    const float* __restrict__ logits,
    u16* __restrict__ dlogits_bf16,
    const int* __restrict__ targets,
    const float* __restrict__ advantages,
    const float* __restrict__ ref_logprobs,
    float* __restrict__ stats,
    int vocab_size,
    float kl_beta,
    float inv_valid
) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + blockDim.x;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_logits = logits + (u64)row * (u64)vocab_size;
    u16* row_out = dlogits_bf16 + (u64)row * (u64)vocab_size;

    int tgt = targets[row];
    bool aligned4 = ((vocab_size & 3) == 0);
    int vec_n = vocab_size >> 2;

    if (tgt < 0 || tgt >= vocab_size) {
        if (aligned4) {
            uint2 z = make_uint2(0u, 0u);
            for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
                reinterpret_cast<uint2*>(row_out)[v4] = z;
            }
        } else {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                row_out[v] = 0u;
            }
        }
        return;
    }

    float m = -1e30f;
    float d = 0.0f;
    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float mx = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
            float mn = fmaxf(m, mx);
            d = d * __expf(m - mn)
              + __expf(x.x - mn)
              + __expf(x.y - mn)
              + __expf(x.z - mn)
              + __expf(x.w - mn);
            m = mn;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float x = row_logits[v];
            float mn = fmaxf(m, x);
            d = d * __expf(m - mn) + __expf(x - mn);
            m = mn;
        }
    }

    s_max[tid] = m;
    s_sum[tid] = d;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid], d1 = s_sum[tid];
            float m2 = s_max[tid + off], d2 = s_sum[tid + off];
            float mn = fmaxf(m1, m2);
            s_max[tid] = mn;
            s_sum[tid] = d1 * __expf(m1 - mn) + d2 * __expf(m2 - mn);
        }
        __syncthreads();
    }

    float max_val = s_max[0];
    float sum_exp = s_sum[0];
    float inv_sum = 1.0f / sum_exp;
    float lp = row_logits[tgt] - (max_val + logf(sum_exp));
    float adv = advantages[row];
    float ref_lp = ref_logprobs[row];
    float log_ratio = fminf(fmaxf(ref_lp - lp, -5.0f), 5.0f);
    float exp_ratio = __expf(log_ratio);
    float kl = exp_ratio - log_ratio - 1.0f;
    float eff_w = (adv + kl_beta * (exp_ratio - 1.0f)) * inv_valid;

    if (tid == 0) {
        atomicAdd(&stats[0], (-adv * lp) + kl_beta * kl);
        atomicAdd(&stats[1], kl);
    }

    if (aligned4) {
        for (int v4 = tid; v4 < vec_n; v4 += blockDim.x) {
            int base = v4 << 2;
            float4 x = reinterpret_cast<const float4*>(row_logits)[v4];
            float g0 = (__expf(x.x - max_val) * inv_sum - ((base     == tgt) ? 1.0f : 0.0f)) * eff_w;
            float g1 = (__expf(x.y - max_val) * inv_sum - ((base + 1 == tgt) ? 1.0f : 0.0f)) * eff_w;
            float g2 = (__expf(x.z - max_val) * inv_sum - ((base + 2 == tgt) ? 1.0f : 0.0f)) * eff_w;
            float g3 = (__expf(x.w - max_val) * inv_sum - ((base + 3 == tgt) ? 1.0f : 0.0f)) * eff_w;
            u16 b0 = f32_to_bf16_rn(g0);
            u16 b1 = f32_to_bf16_rn(g1);
            u16 b2 = f32_to_bf16_rn(g2);
            u16 b3 = f32_to_bf16_rn(g3);
            uint2 out4;
            out4.x = (u32)b0 | ((u32)b1 << 16);
            out4.y = (u32)b2 | ((u32)b3 << 16);
            reinterpret_cast<uint2*>(row_out)[v4] = out4;
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float p = __expf(row_logits[v] - max_val) * inv_sum;
            float g = ((v == tgt) ? (p - 1.0f) : p) * eff_w;
            row_out[v] = f32_to_bf16_rn(g);
        }
    }
}

// ============================================================================
// 8. Global Gradient L2 Norm Reduction & Fused AdamW Optimizer Step
// ============================================================================

// Computes block-wise partial sum of squares and atomicAdds into a single device scalar `norm_sq_scalar[0]`.
// Zero per-parameter host-device syncs!
// Launch: gridDim.x = min((n + 255)/256, 1024), blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void grad_norm_sq_f32(
    const float* __restrict__ grad,
    float* __restrict__ norm_sq_scalar,
    u64 n
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (u64 i = (u64)blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float g = grad[i];
        acc += g * g;
    }
    smem[tid] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(norm_sq_scalar, smem[0]);
    }
}

// Decoupled AdamW update on FP32 master weights, with optional Cautious Weight Decay (`cautious_wd != 0`)
// and fused BF16 shadow cast (`update_bf16 != 0`).
extern "C" __global__ void adamw_step_f32(
    float* __restrict__ w,
    u16* __restrict__ w_bf16,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    u64 n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float grad_scale,
    float inv_bc1,
    float inv_bc2,
    int update_bf16,
    int cautious_wd
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float g = grad[i] * grad_scale;
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;

    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    float u = m_hat / (sqrtf(v_hat) + eps);
    float wi = w[i];
    // Cautious Weight Decay (UT Austin & Google, 2025/2026):
    // Apply decay only on coordinates where update sign aligns with weight sign (`u * w >= 0`).
    float wd_term = (cautious_wd && (u * wi < 0.0f)) ? 0.0f : (weight_decay * wi);
    wi -= lr * (u + wd_term);
    w[i] = wi;

    if (update_bf16) {
        w_bf16[i] = f32_to_bf16_rn(wi);
    }
}

// ============================================================================
// 9. Muon Optimizer Kernels (Nesterov Momentum + Polar Express Scaling + CWD)
// ============================================================================

// Updates EMA momentum `m = beta * m + (1 - beta) * g` and writes Nesterov lookahead
// `u_out = nesterov ? ((1 - beta) * g + beta * m) : m` in FP32.
extern "C" __global__ void muon_momentum_nesterov_f32(
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ u_out,
    u64 n,
    float beta,
    float grad_scale,
    int nesterov
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i] * grad_scale;
    float mi = beta * m[i] + (1.0f - beta) * g;
    m[i] = mi;
    u_out[i] = nesterov ? ((1.0f - beta) * g + beta * mi) : mi;
}

// Scales `src` by `scale` (e.g. `1 / (frob_norm * 1.01 + 1e-7)`) and writes BOTH FP32 and BF16 copies.
extern "C" __global__ void scale_f32_to_bf16_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst_f32,
    u16* __restrict__ dst_bf16,
    u64 n,
    float scale
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float val = src[i] * scale;
    dst_f32[i] = val;
    dst_bf16[i] = f32_to_bf16_rn(val);
}

// Applies orthogonalized Muon update with Kimi-K2 RMS scaling, optional Cautious Weight Decay,
// and fused BF16 weight shadow sync.
extern "C" __global__ void muon_apply_update_f32(
    float* __restrict__ w,
    u16* __restrict__ w_bf16,
    const float* __restrict__ orth,
    u64 n,
    float lr,
    float rms_scale,
    float weight_decay,
    int update_bf16,
    int cautious_wd
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float u = orth[i] * rms_scale;
    float wi = w[i];
    float wd_term = (cautious_wd && (u * wi < 0.0f)) ? 0.0f : (weight_decay * wi);
    wi -= lr * (u + wd_term);
    w[i] = wi;
    if (update_bf16) {
        w_bf16[i] = f32_to_bf16_rn(wi);
    }
}

// ============================================================================
// 10. Blackwell / Ada / Hopper FP8 (E4M3) Dynamic Scaling & Quantization Kernels
//     Zero host syncs, 1-cycle native PTX `cvt.rn.satfinite.e4m3x2.f32` on sm_89+ (RTX 5090 sm_120).
// ============================================================================

__device__ __forceinline__ u16 f32x2_to_e4m3x2_rn(float a, float b) {
#if __CUDA_ARCH__ >= 890
    u16 out;
    // PTX `cvt.rn.satfinite.e4m3x2.f32 d, hi, lo` packs lo -> bits [7:0] and hi -> bits [15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    auto cvt1 = [](float x) -> u8 {
        u32 bits = __float_as_uint(x);
        u32 sign = (bits >> 24) & 0x80u;
        float ax = fabsf(x);
        if (!(ax >= 0.0f)) return (u8)(sign | 0x7Fu);
        if (ax >= 448.0f) return (u8)(sign | 0x7Eu);
        if (ax == 0.0f) return (u8)sign;
        int exp;
        float m = frexpf(ax, &exp);
        int e = exp - 1 + 7;
        if (e <= 0) {
            int mant = __float2int_rn(ax * 512.0f);
            if (mant > 7) return (u8)(sign | 0x08u);
            return (u8)(sign | (mant & 7));
        }
        int mant = __float2int_rn((m * 2.0f - 1.0f) * 8.0f);
        if (mant >= 8) { mant = 0; e += 1; }
        if (e >= 15 && mant >= 7) { e = 15; mant = 6; }
        return (u8)(sign | ((e & 0xF) << 3) | (mant & 7));
    };
    return (u16)cvt1(a) | ((u16)cvt1(b) << 8);
#endif
}

// Computes global `max_i |x[i]|` into a zero-initialized single-float device scalar `out_amax`.
// Launch: gridDim.x <= 1024, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void amax_abs_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_amax,
    u64 n
) {
    extern __shared__ float smem[];
    u32 tid = threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 vec_n = n >> 2;
    float local_max = 0.0f;

    for (u64 i4 = (u64)blockIdx.x * blockDim.x + tid; i4 < vec_n; i4 += stride) {
        float4 v = reinterpret_cast<const float4*>(x)[i4];
        float m0 = fmaxf(fabsf(v.x), fabsf(v.y));
        float m1 = fmaxf(fabsf(v.z), fabsf(v.w));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }
    if (blockIdx.x == 0) {
        for (u64 i = (vec_n << 2) + tid; i < n; i += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(x[i]));
        }
    }

    smem[tid] = local_max;
    __syncthreads();
    for (u32 off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && smem[tid + off] > smem[tid]) {
            smem[tid] = smem[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        // Non-negative IEEE-754 floats preserve exact ordering under signed 32-bit int comparison!
        atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(smem[0]));
    }
}

// Quantizes FP32 tensor `x[n]` into E4M3 `out[n]` using device `amax_ptr[0]` and writes
// `out_descale[0] = max(amax, 1e-12) / 448.0f` for cuBLASLt `A_SCALE_POINTER`/`B_SCALE_POINTER`.
// Launch: gridDim.x = ceil(ceil(n/4) / 256), blockDim.x = 256
extern "C" __global__ void quantize_f32_to_fp8_e4m3_kernel(
    const float* __restrict__ x,
    u8* __restrict__ out,
    const float* __restrict__ amax_ptr,
    float* __restrict__ out_descale,
    u64 n
) {
    float amax = amax_ptr[0];
    float descale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    float inv_scale = 1.0f / descale;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_descale[0] = descale;
    }

    u64 idx4 = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 base = idx4 * 4;
    if (base + 3 < n) {
        float4 v = reinterpret_cast<const float4*>(x)[idx4];
        u16 p01 = f32x2_to_e4m3x2_rn(v.x * inv_scale, v.y * inv_scale);
        u16 p23 = f32x2_to_e4m3x2_rn(v.z * inv_scale, v.w * inv_scale);
        u32 packed = (u32)p01 | ((u32)p23 << 16);
        reinterpret_cast<u32*>(out)[idx4] = packed;
    } else {
        for (u64 i = base; i < n && i < base + 4; ++i) {
            u16 p = f32x2_to_e4m3x2_rn(x[i] * inv_scale, 0.0f);
            out[i] = (u8)(p & 0xFFu);
        }
    }
}

// Fused 32x32 shared-memory tiled transpose + E4M3 quantization:
// `x[rows, cols]` (row-major FP32) -> `out_t[cols, rows]` (row-major E4M3 u8).
// Launch: gridDim = ((cols+31)/32, (rows+31)/32, 1), blockDim = (32, 8, 1)
extern "C" __global__ void transpose_quantize_f32_to_fp8_e4m3_kernel(
    const float* __restrict__ x,
    u8* __restrict__ out_t,
    const float* __restrict__ amax_ptr,
    float* __restrict__ out_descale,
    int rows,
    int cols,
    int write_scale
) {
    __shared__ u8 tile[32][33];

    float amax = amax_ptr[0];
    float descale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    float inv_scale = 1.0f / descale;

    if (write_scale && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        out_descale[0] = descale;
    }

    int c = blockIdx.x * 32 + threadIdx.x;
    int r0 = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int dy = 0; dy < 32; dy += 8) {
        int r = r0 + dy;
        u8 q = 0u;
        if (r < rows && c < cols) {
            u16 p = f32x2_to_e4m3x2_rn(x[(u64)r * cols + c] * inv_scale, 0.0f);
            q = (u8)(p & 0xFFu);
        }
        tile[threadIdx.y + dy][threadIdx.x] = q;
    }
    __syncthreads();

    int out_r = blockIdx.y * 32 + threadIdx.x;
    int out_c0 = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int dy = 0; dy < 32; dy += 8) {
        int out_c = out_c0 + dy;
        if (out_c < cols && out_r < rows) {
            out_t[(u64)out_c * rows + out_r] = tile[threadIdx.x][threadIdx.y + dy];
        }
    }
}

// Single-pass fused dual FP8 E4M3 quantization: reads FP32 `x[rows, cols]` ONCE and writes BOTH
// row-major `out[rows, cols]` AND transposed `out_t[cols, rows]` via a 32x32 shared-memory tile!
// Cuts FP32 memory reads by 50% and halves kernel launches across all backward linears & sync_fp8.
// Launch: gridDim = ((cols+31)/32, (rows+31)/32, 1), blockDim = (32, 8, 1)
extern "C" __global__ void quantize_dual_f32_to_fp8_e4m3_kernel(
    const float* __restrict__ x,
    u8* __restrict__ out,
    u8* __restrict__ out_t,
    const float* __restrict__ amax_ptr,
    float* __restrict__ out_descale,
    int rows,
    int cols
) {
    __shared__ u8 tile[32][33];

    float amax = amax_ptr[0];
    float descale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    float inv_scale = 1.0f / descale;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        out_descale[0] = descale;
    }

    int c = blockIdx.x * 32 + threadIdx.x;
    int r0 = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int dy = 0; dy < 32; dy += 8) {
        int r = r0 + dy;
        u8 q = 0u;
        if (r < rows && c < cols) {
            u64 idx = (u64)r * cols + c;
            u16 p = f32x2_to_e4m3x2_rn(x[idx] * inv_scale, 0.0f);
            q = (u8)(p & 0xFFu);
            out[idx] = q;
        }
        tile[threadIdx.y + dy][threadIdx.x] = q;
    }
    __syncthreads();

    int out_r = blockIdx.y * 32 + threadIdx.x;
    int out_c0 = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int dy = 0; dy < 32; dy += 8) {
        int out_c = out_c0 + dy;
        if (out_c < cols && out_r < rows) {
            out_t[(u64)out_c * rows + out_r] = tile[threadIdx.x][threadIdx.y + dy];
        }
    }
}

// ============================================================================
// 11. Value Residuals (ResFormer / modded-nanogpt): v_eff = (1 - lam) * v_raw + lam * v0
//     where lam = sigmoid(alpha[0]). Zero host syncs in forward & fused backward!
// ============================================================================

extern "C" __global__ void value_residual_fwd_f32(
    const float* __restrict__ v_raw,
    const float* __restrict__ v0,
    float* __restrict__ v_out,
    const float* __restrict__ alpha_ptr,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float lam = 1.0f / (1.0f + expf(-alpha_ptr[0]));
        v_out[i] = (1.0f - lam) * v_raw[i] + lam * v0[i];
    }
}

// Fused exact backward:
//   dv_raw[i]     = (1 - lam) * dv_eff[i]
//   dv0_accum[i] += lam * dv_eff[i]
//   dalpha_g[0]  += lam * (1 - lam) * sum_i dv_eff[i] * (v0[i] - v_raw[i])
// Launch: gridDim.x <= 1024, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void value_residual_bwd_f32(
    const float* __restrict__ dv_eff,
    const float* __restrict__ v_raw,
    const float* __restrict__ v0,
    float* __restrict__ dv_raw,
    float* __restrict__ dv0_accum,
    const float* __restrict__ alpha_ptr,
    float* __restrict__ dalpha_g,
    u64 n
) {
    extern __shared__ float smem[];
    u32 tid = threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;

    float lam = 1.0f / (1.0f + expf(-alpha_ptr[0]));
    float one_minus = 1.0f - lam;
    float dlam_dalpha = lam * one_minus;

    float local_dot = 0.0f;
    for (u64 i = (u64)blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float g = dv_eff[i];
        dv_raw[i] = one_minus * g;
        dv0_accum[i] += lam * g;
        local_dot += g * (v0[i] - v_raw[i]);
    }

    smem[tid] = local_dot;
    __syncthreads();
    for (u32 off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(dalpha_g, smem[0] * dlam_dalpha);
    }
}
