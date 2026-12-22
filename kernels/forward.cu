// Native Rust + CUDA forward Transformer & GGML quantized kernels for poe2-engine.
// Compiled directly to native SASS CUBIN (e.g. sm_120 on RTX 5090) via NVRTC.
// Zero external CUDA headers required.

typedef unsigned char      u8;
typedef signed char        i8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;

__device__ __forceinline__ float fp16_to_f32(u16 h) {
    u32 sign = (u32)(h & 0x8000u) << 16;
    u32 exp  = (h >> 10) & 0x1Fu;
    u32 mant = h & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        // Subnormal binary16 -> normal binary32
        float f = (float)mant * 5.9604644775390625e-8f; // 2^-24
        return (sign != 0u) ? -f : f;
    } else if (exp == 31u) {
        u32 bits = sign | 0x7F800000u | (mant << 13);
        return __uint_as_float(bits);
    } else {
        u32 bits = sign | ((exp + 112u) << 23) | (mant << 13);
        return __uint_as_float(bits);
    }
}

__device__ __forceinline__ float bf16_to_f32(u16 b) {
    return __uint_as_float(((u32)b) << 16);
}

__device__ __forceinline__ u16 read_u16_unaligned(const u8* p) {
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const u8* q, u8* d, u8* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// ============================================================================
// 1. Dequantizing Embedding Row Lookups: out[0..dim] = W[token_id, 0..dim]
// ============================================================================

extern "C" __global__ void embed_f32(const float* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        out[i] = w[(u64)token_id * dim + i];
    }
}

extern "C" __global__ void embed_f16(const u16* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        out[i] = fp16_to_f32(w[(u64)token_id * dim + i]);
    }
}

extern "C" __global__ void embed_bf16(const u16* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        out[i] = bf16_to_f32(w[(u64)token_id * dim + i]);
    }
}

extern "C" __global__ void embed_q8_0(const u8* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int n_blocks = dim / 32;
        int b = i / 32;
        int l = i % 32;
        const u8* blk = w + ((u64)token_id * n_blocks + b) * 34ull;
        float d = fp16_to_f32(read_u16_unaligned(blk));
        i8 q = (i8)blk[2 + l];
        out[i] = d * (float)q;
    }
}

extern "C" __global__ void embed_q4_0(const u8* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int n_blocks = dim / 32;
        int b = i / 32;
        int l = i % 32;
        const u8* blk = w + ((u64)token_id * n_blocks + b) * 18ull;
        float d = fp16_to_f32(read_u16_unaligned(blk));
        int q = (l < 16) ? ((int)(blk[2 + l] & 0x0Fu) - 8) : ((int)(blk[2 + (l - 16)] >> 4) - 8);
        out[i] = d * (float)q;
    }
}

extern "C" __global__ void embed_q4_k(const u8* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int n_blocks = dim / 256;
        int b = i / 256;
        int r = i % 256;
        const u8* blk = w + ((u64)token_id * n_blocks + b) * 144ull;
        float d    = fp16_to_f32(read_u16_unaligned(blk));
        float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
        const u8* scales = blk + 4;
        const u8* qs = blk + 16;

        int group = r / 64;     // 0..3
        int within = r % 64;    // 0..63
        int is = group * 2 + (within >= 32 ? 1 : 0);
        int l = within & 31;
        u8 sc, m;
        get_scale_min_k4(is, scales, &sc, &m);
        u8 byte = qs[group * 32 + l];
        int q = (within < 32) ? (byte & 0x0Fu) : (byte >> 4);
        out[i] = (d * (float)sc) * (float)q - (dmin * (float)m);
    }
}

extern "C" __global__ void embed_q5_k(const u8* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int n_blocks = dim / 256;
        int b = i / 256;
        int r = i % 256;
        const u8* blk = w + ((u64)token_id * n_blocks + b) * 176ull;
        float d    = fp16_to_f32(read_u16_unaligned(blk));
        float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
        const u8* scales = blk + 4;
        const u8* qh = blk + 16;
        const u8* qs = blk + 48;

        int group = r / 64;
        int within = r % 64;
        int is = group * 2 + (within >= 32 ? 1 : 0);
        int l = within & 31;
        u8 sc, m;
        get_scale_min_k4(is, scales, &sc, &m);
        u8 byte = qs[group * 32 + l];
        int lo = (within < 32) ? (byte & 0x0Fu) : (byte >> 4);
        u8 mask = (u8)(1u << (group * 2 + (within >= 32 ? 1 : 0)));
        int hi = (qh[l] & mask) ? 16 : 0;
        out[i] = (d * (float)sc) * (float)(lo + hi) - (dmin * (float)m);
    }
}

extern "C" __global__ void embed_q6_k(const u8* __restrict__ w, int token_id, float* __restrict__ out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int n_blocks = dim / 256;
        int b = i / 256;
        int r = i % 256;
        const u8* blk = w + ((u64)token_id * n_blocks + b) * 210ull;
        const u8* ql_base = blk;
        const u8* qh_base = blk + 128;
        const i8* sc_base = (const i8*)(blk + 192);
        float d = fp16_to_f32(read_u16_unaligned(blk + 208));

        int half = r / 128;        // 0 or 1
        int rem  = r % 128;        // 0..127
        int quad = rem / 32;       // 0..3
        int l    = rem & 31;       // 0..31
        int is   = l >> 4;         // 0 or 1

        const u8* ql = ql_base + half * 64;
        const u8* qh = qh_base + half * 32;
        const i8* sc = sc_base + half * 8;

        int q = 0;
        int sc_idx = 0;
        if (quad == 0) {
            q = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            sc_idx = is + 0;
        } else if (quad == 1) {
            q = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            sc_idx = is + 2;
        } else if (quad == 2) {
            q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            sc_idx = is + 4;
        } else {
            q = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            sc_idx = is + 6;
        }
        out[i] = d * (float)sc[sc_idx] * (float)q;
    }
}

// ============================================================================
// 2. Warp-Reduced Matrix-Vector Multiplies: y[row] = W[row, :] · x + bias[row]
//    Launch: blockDim.x = 256 (8 warps -> 8 rows/block), gridDim.x = (out_dim + 7) / 8
// ============================================================================

extern "C" __global__ void matvec_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    const float* w_row = w + (u64)row * in_dim;
    float sum = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        sum += w_row[i] * __ldg(&x[i]);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_f16(
    const u16* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    const u16* w_row = w + (u64)row * in_dim;
    float sum = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        sum += fp16_to_f32(w_row[i]) * __ldg(&x[i]);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_bf16(
    const u16* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    const u16* w_row = w + (u64)row * in_dim;
    float sum = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        sum += bf16_to_f32(w_row[i]) * __ldg(&x[i]);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_q8_0(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int n_blocks = in_dim / 32;
    const u8* row_ptr = w + (u64)row * (u64)n_blocks * 34ull;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const u8* blk = row_ptr + (u64)b * 34ull;
        float d = fp16_to_f32(read_u16_unaligned(blk));
        i8 q = (i8)blk[2 + lane];
        sum += (d * (float)q) * __ldg(&x[b * 32 + lane]);
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_q4_0(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int n_blocks = in_dim / 32;
    const u8* row_ptr = w + (u64)row * (u64)n_blocks * 18ull;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const u8* blk = row_ptr + (u64)b * 18ull;
        float d = fp16_to_f32(read_u16_unaligned(blk));
        int q = (lane < 16)
            ? ((int)(blk[2 + lane] & 0x0Fu) - 8)
            : ((int)(blk[2 + (lane - 16)] >> 4) - 8);
        sum += (d * (float)q) * __ldg(&x[b * 32 + lane]);
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_q4_k(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int n_blocks = in_dim / 256;
    const u8* row_ptr = w + (u64)row * (u64)n_blocks * 144ull;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const u8* blk = row_ptr + (u64)b * 144ull;
        float d    = fp16_to_f32(read_u16_unaligned(blk));
        float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
        const u8* scales = blk + 4;
        const u8* qs = blk + 16;
        const float* xb = x + b * 256;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            u8 sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2,     scales, &sc1, &m1);
            get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;

            u8 byte = qs[g * 32 + lane];
            float w1 = d1 * (float)(byte & 0x0Fu) - min1;
            float w2 = d2 * (float)(byte >> 4)    - min2;

            sum += w1 * __ldg(&xb[g * 64 + lane]) + w2 * __ldg(&xb[g * 64 + 32 + lane]);
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_q5_k(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int n_blocks = in_dim / 256;
    const u8* row_ptr = w + (u64)row * (u64)n_blocks * 176ull;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const u8* blk = row_ptr + (u64)b * 176ull;
        float d    = fp16_to_f32(read_u16_unaligned(blk));
        float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
        const u8* scales = blk + 4;
        const u8* qh = blk + 16;
        const u8* qs = blk + 48;
        const float* xb = x + b * 256;
        u8 hi_byte = qh[lane];

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            u8 sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2,     scales, &sc1, &m1);
            get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;

            u8 byte = qs[g * 32 + lane];
            int h1 = (hi_byte & (1u << (g * 2)))     ? 16 : 0;
            int h2 = (hi_byte & (1u << (g * 2 + 1))) ? 16 : 0;

            float w1 = d1 * (float)((byte & 0x0Fu) + h1) - min1;
            float w2 = d2 * (float)((byte >> 4)    + h2) - min2;

            sum += w1 * __ldg(&xb[g * 64 + lane]) + w2 * __ldg(&xb[g * 64 + 32 + lane]);
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void matvec_q6_k(
    const u8* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int has_bias
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int n_blocks = in_dim / 256;
    const u8* row_ptr = w + (u64)row * (u64)n_blocks * 210ull;
    int is = lane >> 4;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const u8* blk = row_ptr + (u64)b * 210ull;
        const u8* ql_base = blk;
        const u8* qh_base = blk + 128;
        const i8* sc_base = (const i8*)(blk + 192);
        float d = fp16_to_f32(read_u16_unaligned(blk + 208));
        const float* xb = x + b * 256;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const u8* ql = ql_base + half * 64;
            const u8* qh = qh_base + half * 32;
            const i8* sc = sc_base + half * 8;
            const float* xh = xb + half * 128;

            u8 ql0 = ql[lane];
            u8 ql1 = ql[lane + 32];
            u8 qhv = qh[lane];

            int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

            sum += d * (
                (float)sc[is + 0] * (float)q1 * __ldg(&xh[lane + 0])  +
                (float)sc[is + 2] * (float)q2 * __ldg(&xh[lane + 32]) +
                (float)sc[is + 4] * (float)q3 * __ldg(&xh[lane + 64]) +
                (float)sc[is + 6] * (float)q4 * __ldg(&xh[lane + 96])
            );
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = sum + (has_bias ? bias[row] : 0.0f);
    }
}

// ============================================================================
// 3. Transformer Ops: RMSNorm, Per-Head RMSNorm (Qwen3), RoPE, KV-Cache, GQA, SwiGLU
// ============================================================================

extern "C" __global__ void rmsnorm_vec_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int dim,
    float eps
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        local_sum += v * v;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

// In-place per-head RMSNorm (used by Qwen3 for attn_q_norm & attn_k_norm).
// Launch: gridDim.x = num_heads, blockDim.x = 128, shared_mem = 128 * sizeof(float)
extern "C" __global__ void rmsnorm_heads_inplace_f32(
    float* __restrict__ x,
    const float* __restrict__ weight,
    int head_dim,
    float eps
) {
    extern __shared__ float smem[];
    int head = blockIdx.x;
    int tid = threadIdx.x;
    float* x_head = x + head * head_dim;

    float local_sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = x_head[i];
        local_sum += v * v;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / (float)head_dim + eps);
    for (int i = tid; i < head_dim; i += blockDim.x) {
        x_head[i] = x_head[i] * inv_rms * weight[i];
    }
}

// In-place RoPE (full or partial) for a multi-head vector `[num_heads, head_dim]`.
// Only the first `rope_dim` elements of each head are rotated; `rope_dim..head_dim` are preserved.
// is_neox == 0 -> Llama interleaved pairs (2i, 2i+1)
// is_neox == 1 -> Qwen2/Qwen3/Qwen3.5 NeoX split-half pairs (i, i + rope_dim/2)
extern "C" __global__ void rope_inplace_f32(
    float* __restrict__ x,
    int num_heads,
    int head_dim,
    int rope_dim,
    int pos,
    float rope_theta,
    int is_neox
) {
    int half = rope_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = num_heads * half;
    if (idx >= total_pairs) return;

    int head = idx / half;
    int i = idx % half;

    float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    float* hptr = x + head * head_dim;
    int idx0 = is_neox ? i : (2 * i);
    int idx1 = is_neox ? (i + half) : (2 * i + 1);

    float x0 = hptr[idx0];
    float x1 = hptr[idx1];
    hptr[idx0] = x0 * c - x1 * s;
    hptr[idx1] = x0 * s + x1 * c;
}

extern "C" __global__ void kv_cache_store_f32(
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int pos,
    int kv_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        u64 dst = (u64)pos * (u64)kv_dim + (u64)i;
        k_cache[dst] = k_cur[i];
        v_cache[dst] = v_cur[i];
    }
}

// Multi-head / Grouped-Query Causal Attention for decode at step `pos` (attending to 0..=pos).
// Launch: gridDim.x = num_q_heads, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void gqa_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ scores,
    float* __restrict__ out,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int pos,
    int max_seq
) {
    extern __shared__ float smem[];
    int qh = blockIdx.x;
    int tid = threadIdx.x;
    int kv_group = num_q_heads / num_kv_heads;
    int kvh = qh / kv_group;
    int kv_dim = num_kv_heads * head_dim;
    int seq_len = pos + 1;

    const float* q_head = q + qh * head_dim;
    float* head_scores = scores + (u64)qh * (u64)max_seq;
    float scale = rsqrtf((float)head_dim);

    // Pass 1: Compute attention logits Q · K_t * scale and local max
    float local_max = -1e30f;
    for (int t = tid; t < seq_len; t += blockDim.x) {
        const float* k_vec = k_cache + (u64)t * (u64)kv_dim + kvh * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_head[d] * k_vec[d];
        }
        float s = dot * scale;
        head_scores[t] = s;
        if (s > local_max) local_max = s;
    }

    smem[tid] = local_max;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off && smem[tid + off] > smem[tid]) {
            smem[tid] = smem[tid + off];
        }
        __syncthreads();
    }
    float max_score = smem[0];

    // Pass 2: Softmax numerator exp(s - max) and denominator sum
    float local_sum = 0.0f;
    for (int t = tid; t < seq_len; t += blockDim.x) {
        float p = expf(head_scores[t] - max_score);
        head_scores[t] = p;
        local_sum += p;
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    float inv_sum = 1.0f / smem[0];

    // Normalize scores once so Pass 3 only multiplies
    for (int t = tid; t < seq_len; t += blockDim.x) {
        head_scores[t] *= inv_sum;
    }
    __syncthreads();

    // Pass 3: Weighted sum over V cache for each feature dim d in 0..head_dim
    float* out_head = out + qh * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            const float* v_vec = v_cache + (u64)t * (u64)kv_dim + kvh * head_dim;
            acc += head_scores[t] * v_vec[d];
        }
        out_head[d] = acc;
    }
}

extern "C" __global__ void swiglu_inplace_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        gate[i] = silu * up[i];
    }
}

extern "C" __global__ void residual_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

// ============================================================================
// 4. Qwen3.5 Hybrid Kernels: Gated Full Attention + Gated DeltaNet (Linear SSM)
// ============================================================================

// Splits per-head interleaved Q+Gate projection `[num_heads, 2 * head_dim]` into
// contiguous `q[num_heads * head_dim]` and `gate[num_heads * head_dim]`.
extern "C" __global__ void split_q_gate_f32(
    const float* __restrict__ q_full,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int num_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_heads * head_dim;
    if (idx >= total) return;

    int h = idx / head_dim;
    int d = idx % head_dim;
    int base = h * (2 * head_dim);
    q_out[idx] = q_full[base + d];
    gate_out[idx] = q_full[base + head_dim + d];
}

// Applies sigmoid output gate in-place: `x[i] *= sigmoid(gate[i])`.
extern "C" __global__ void mul_sigmoid_inplace_f32(
    float* __restrict__ x,
    const float* __restrict__ gate,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        x[i] *= sig;
    }
}

// Causal 1D depthwise convolution step + state shift + SiLU activation.
// conv_state layout: `[conv_dim, d_conv - 1]` (oldest at 0, most recent at d_conv - 2).
// conv_weight layout (GGML): `[conv_dim, d_conv]` (tap 0 = oldest .. tap d_conv-1 = current).
extern "C" __global__ void ssm_conv1d_step_silu_f32(
    const float* __restrict__ x_in,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_weight,
    float* __restrict__ out,
    int conv_dim,
    int d_conv
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;

    int hist_len = d_conv - 1;
    float* st = conv_state + (u64)ch * hist_len;
    const float* w = conv_weight + (u64)ch * d_conv;

    float acc = 0.0f;
    for (int k = 0; k < hist_len; ++k) {
        acc += st[k] * w[k];
    }
    float cur = x_in[ch];
    acc += cur * w[hist_len];

    // Shift state left by 1 and append current input
    for (int k = 0; k + 1 < hist_len; ++k) {
        st[k] = st[k + 1];
    }
    if (hist_len > 0) {
        st[hist_len - 1] = cur;
    }

    // SiLU activation
    out[ch] = acc / (1.0f + expf(-acc));
}

// Fused Qwen3.5 Gated DeltaNet recurrent step for 1 token across all V-heads.
// Launch: gridDim.x = num_v_heads, blockDim.x = state_size (e.g. 128),
//         shared_mem = (2 * state_size + 256) * sizeof(float)
// State layout: `state[h, col, i]` where `h in 0..num_v_heads`, `col in 0..state_size`, `i in 0..state_size`.
// Matches `llama.cpp/src/models/qwen35.cpp` + `ggml-cuda/gated_delta_net.cu` exactly:
//   - Q/K L2 norm: x_hat = x * rsqrt(sum(x^2) / S_v + eps) / sqrt(S_v)
//   - k_head = v_head % num_k_heads (exact `fastmodulo(h_idx, neqk1)` mapping!)
//   - beta = sigmoid(beta_raw[h])
//   - g = exp(softplus(alpha_raw[h] + ssm_dt[h]) * ssm_a[h])
//   - kv[col] = sum_i S[col, i] * k_hat[i]
//   - delta[col] = (v[col] - g * kv[col]) * beta
//   - S[col, i] = g * S[col, i] + k_hat[i] * delta[col]
//   - out[col] = (sum_i S[col, i] * q_hat[i]) * (1 / sqrt(S_v))
extern "C" __global__ void gated_delta_net_step_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int num_k_heads,
    int num_v_heads,
    int state_size,
    float eps
) {
    extern __shared__ float smem[];
    float* s_q   = smem;
    float* s_k   = smem + state_size;
    float* s_red = smem + 2 * state_size;

    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..state_size-1 (also acts as column index `col`)
    if (h >= num_v_heads || tid >= state_size) return;

    int k_head = h % num_k_heads;
    int key_dim = num_k_heads * state_size;

    const float* q_src = qkv_conv + k_head * state_size;
    const float* k_src = qkv_conv + key_dim + k_head * state_size;
    const float* v_src = qkv_conv + 2 * key_dim + h * state_size;

    float qv = q_src[tid];
    float kv = k_src[tid];

    // Reduce sum of squares for Q
    s_red[tid] = qv * qv;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float inv_sqrt_sv = rsqrtf((float)state_size);
    float q_scale = rsqrtf(s_red[0] / (float)state_size + eps) * inv_sqrt_sv;
    s_q[tid] = qv * q_scale;
    __syncthreads();

    // Reduce sum of squares for K
    s_red[tid] = kv * kv;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float k_scale = rsqrtf(s_red[0] / (float)state_size + eps) * inv_sqrt_sv;
    s_k[tid] = kv * k_scale;
    __syncthreads();

    // Head-level scalars beta and decay g
    float beta_val = 1.0f / (1.0f + expf(-beta_raw[h]));
    float alpha_b = alpha_raw[h] + ssm_dt[h];
    float alpha_sp = (alpha_b > 20.0f) ? alpha_b : log1pf(expf(alpha_b));
    float g_val = expf(alpha_sp * ssm_a[h]);

    // Thread `tid` owns state column `col = tid`, stored transposed as `S[h, i, col]`
    // so threads 0..31 access contiguous 128-byte coalesced segments at every step `i`.
    int col = tid;
    float* s_head = ssm_state + (u64)h * (u64)state_size * (u64)state_size;

    float kv_dot = 0.0f;
    for (int i = 0; i < state_size; ++i) {
        kv_dot += s_head[i * state_size + col] * s_k[i];
    }

    float delta_col = (v_src[col] - g_val * kv_dot) * beta_val;

    float attn_col = 0.0f;
    for (int i = 0; i < state_size; ++i) {
        int idx = i * state_size + col;
        float s_new = g_val * s_head[idx] + s_k[i] * delta_col;
        s_head[idx] = s_new;
        attn_col += s_new * s_q[i];
    }

    out[h * state_size + col] = attn_col * inv_sqrt_sv;
}

// Per-head RMSNorm multiplied by SiLU(z) — Qwen3.5 `build_norm_gated(output, ssm_norm, z)`.
// Launch: gridDim.x = num_v_heads, blockDim.x = 128, shared_mem = 128 * sizeof(float)
extern "C" __global__ void rmsnorm_heads_gated_silu_f32(
    float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ z_gate,
    int head_dim,
    float eps
) {
    extern __shared__ float smem[];
    int head = blockIdx.x;
    int tid = threadIdx.x;
    float* x_head = x + head * head_dim;
    const float* z_head = z_gate + head * head_dim;

    float local_sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = x_head[i];
        local_sum += v * v;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / (float)head_dim + eps);
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float zv = z_head[i];
        float z_silu = zv / (1.0f + expf(-zv));
        x_head[i] = (x_head[i] * inv_rms * weight[i]) * z_silu;
    }
}

// ============================================================================
// 5. Batched Prefill & Matrix Dequantization Kernels (cuBLAS SGEMM Accelerated)
//    Eliminates per-token WDDM launch overhead (20x-80x prefill & embedding speedup!)
// ============================================================================

extern "C" __global__ void dequant_f16_to_f32(const u16* __restrict__ src, float* __restrict__ dst, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fp16_to_f32(src[i]);
}

extern "C" __global__ void dequant_bf16_to_f32(const u16* __restrict__ src, float* __restrict__ dst, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

// Launch: blockDim.x = 256 (8 warps = 8 blocks of 32), gridDim.x = (n_blocks + 7) / 8
extern "C" __global__ void dequant_q8_0_to_f32(const u8* __restrict__ src, float* __restrict__ dst, u64 n_blocks) {
    u64 blk_idx = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk_idx >= n_blocks) return;
    const u8* blk = src + blk_idx * 34ull;
    float d = fp16_to_f32(read_u16_unaligned(blk));
    dst[blk_idx * 32ull + lane] = d * (float)(i8)blk[2 + lane];
}

extern "C" __global__ void dequant_q4_0_to_f32(const u8* __restrict__ src, float* __restrict__ dst, u64 n_blocks) {
    u64 blk_idx = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk_idx >= n_blocks) return;
    const u8* blk = src + blk_idx * 18ull;
    float d = fp16_to_f32(read_u16_unaligned(blk));
    int q = (lane < 16) ? ((int)(blk[2 + lane] & 0x0Fu) - 8) : ((int)(blk[2 + (lane - 16)] >> 4) - 8);
    dst[blk_idx * 32ull + lane] = d * (float)q;
}

// Launch: blockDim.x = 256 (8 warps = 8 super-blocks of 256), gridDim.x = (n_blocks + 7) / 8
extern "C" __global__ void dequant_q4_k_to_f32(const u8* __restrict__ src, float* __restrict__ dst, u64 n_blocks) {
    u64 blk_idx = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk_idx >= n_blocks) return;

    const u8* blk = src + blk_idx * 144ull;
    float d    = fp16_to_f32(read_u16_unaligned(blk));
    float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
    const u8* scales = blk + 4;
    const u8* qs = blk + 16;
    float* out = dst + blk_idx * 256ull;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        u8 sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2,     scales, &sc1, &m1);
        get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
        u8 byte = qs[g * 32 + lane];
        out[g * 64 + lane]      = (d * (float)sc1) * (float)(byte & 0x0Fu) - (dmin * (float)m1);
        out[g * 64 + 32 + lane] = (d * (float)sc2) * (float)(byte >> 4)    - (dmin * (float)m2);
    }
}

extern "C" __global__ void dequant_q5_k_to_f32(const u8* __restrict__ src, float* __restrict__ dst, u64 n_blocks) {
    u64 blk_idx = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk_idx >= n_blocks) return;

    const u8* blk = src + blk_idx * 176ull;
    float d    = fp16_to_f32(read_u16_unaligned(blk));
    float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
    const u8* scales = blk + 4;
    const u8* qh = blk + 16;
    const u8* qs = blk + 48;
    float* out = dst + blk_idx * 256ull;
    u8 hi_byte = qh[lane];

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        u8 sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2,     scales, &sc1, &m1);
        get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
        u8 byte = qs[g * 32 + lane];
        int h1 = (hi_byte & (1u << (g * 2)))     ? 16 : 0;
        int h2 = (hi_byte & (1u << (g * 2 + 1))) ? 16 : 0;
        out[g * 64 + lane]      = (d * (float)sc1) * (float)((byte & 0x0Fu) + h1) - (dmin * (float)m1);
        out[g * 64 + 32 + lane] = (d * (float)sc2) * (float)((byte >> 4)    + h2) - (dmin * (float)m2);
    }
}

extern "C" __global__ void dequant_q6_k_to_f32(const u8* __restrict__ src, float* __restrict__ dst, u64 n_blocks) {
    u64 blk_idx = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk_idx >= n_blocks) return;

    const u8* blk = src + blk_idx * 210ull;
    const u8* ql_base = blk;
    const u8* qh_base = blk + 128;
    const i8* sc_base = (const i8*)(blk + 192);
    float d = fp16_to_f32(read_u16_unaligned(blk + 208));
    float* out = dst + blk_idx * 256ull;
    int is = lane >> 4;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const u8* ql = ql_base + half * 64;
        const u8* qh = qh_base + half * 32;
        const i8* sc = sc_base + half * 8;
        float* oh = out + half * 128;

        u8 ql0 = ql[lane];
        u8 ql1 = ql[lane + 32];
        u8 qhv = qh[lane];

        int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

        oh[lane + 0]  = d * (float)sc[is + 0] * (float)q1;
        oh[lane + 32] = d * (float)sc[is + 2] * (float)q2;
        oh[lane + 64] = d * (float)sc[is + 4] * (float)q3;
        oh[lane + 96] = d * (float)sc[is + 6] * (float)q4;
    }
}

extern "C" __global__ void add_bias_batch_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int seq_len,
    int out_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * out_dim;
    if (idx < total) {
        y[idx] += bias[idx % out_dim];
    }
}

// Batched RMSNorm: gridDim.x = seq_len, blockDim.x = 256, shared_mem = 256 * sizeof(float)
extern "C" __global__ void rmsnorm_batch_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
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
    for (int i = tid; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv_rms * weight[i];
    }
}

// Batched RoPE for `[seq_len, num_heads, head_dim]` starting at `start_pos`.
extern "C" __global__ void rope_batch_inplace_f32(
    float* __restrict__ x,
    int seq_len,
    int num_heads,
    int head_dim,
    int rope_dim,
    int start_pos,
    float rope_theta,
    int is_neox
) {
    int half = rope_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * half;
    if (idx >= total) return;

    int i = idx % half;
    int rem = idx / half;
    int head = rem % num_heads;
    int t = rem / num_heads;
    int pos = start_pos + t;

    float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    float* hptr = x + ((u64)t * num_heads + head) * head_dim;
    int idx0 = is_neox ? i : (2 * i);
    int idx1 = is_neox ? (i + half) : (2 * i + 1);

    float x0 = hptr[idx0];
    float x1 = hptr[idx1];
    hptr[idx0] = x0 * c - x1 * s;
    hptr[idx1] = x0 * s + x1 * c;
}

extern "C" __global__ void kv_cache_store_batch_f32(
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int start_pos,
    int seq_len,
    int kv_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * kv_dim;
    if (idx < total) {
        int t = idx / kv_dim;
        int d = idx % kv_dim;
        u64 dst = (u64)(start_pos + t) * (u64)kv_dim + (u64)d;
        k_cache[dst] = k_batch[idx];
        v_cache[dst] = v_batch[idx];
    }
}

// Batched Causal GQA Prefill using online softmax (zero `max_seq` score scratch needed!).
// Launch: gridDim = (num_q_heads, seq_len, 1), blockDim = (128, 1, 1), shared_mem = (head_dim + 128) * sizeof(float)
extern "C" __global__ void gqa_attention_prefill_f32(
    const float* __restrict__ q_batch,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out_batch,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos
) {
    extern __shared__ float smem[];
    float* s_q   = smem;
    float* s_red = smem + head_dim;

    int qh = blockIdx.x;
    int t_q = blockIdx.y;
    int tid = threadIdx.x;
    int abs_pos = start_pos + t_q;
    int kv_group = num_q_heads / num_kv_heads;
    int kvh = qh / kv_group;
    int kv_dim = num_kv_heads * head_dim;
    int q_dim = num_q_heads * head_dim;

    const float* q_vec = q_batch + (u64)t_q * q_dim + qh * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_vec[d];
    }
    __syncthreads();

    float scale = rsqrtf((float)head_dim);

    // Online FlashAttention-style single-pass over keys k = 0..=abs_pos.
    // Each thread `tid` accumulates output elements d = tid, tid + blockDim.x, ...
    // Max supported head_dim <= 256 -> at most 2 output elements per thread with blockDim=128!
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int d0 = tid;
    int d1 = tid + blockDim.x;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int k_pos = 0; k_pos <= abs_pos; ++k_pos) {
        const float* k_vec = k_cache + (u64)k_pos * kv_dim + kvh * head_dim;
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

        const float* v_vec = v_cache + (u64)k_pos * kv_dim + kvh * head_dim;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * v_vec[d0];
        if (d1 < head_dim) acc1 = acc1 * alpha + p * v_vec[d1];
        __syncthreads();
    }

    float inv_l = 1.0f / l_sum;
    float* out_vec = out_batch + (u64)t_q * q_dim + qh * head_dim;
    if (d0 < head_dim) out_vec[d0] = acc0 * inv_l;
    if (d1 < head_dim) out_vec[d1] = acc1 * inv_l;
}

// Batched split of `[seq_len, num_heads, 2 * head_dim]` into `q[seq_len, q_dim]` and `gate[seq_len, q_dim]`.
extern "C" __global__ void split_q_gate_batch_f32(
    const float* __restrict__ q_full,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_dim = num_heads * head_dim;
    int total = seq_len * q_dim;
    if (idx >= total) return;

    int t = idx / q_dim;
    int rem = idx % q_dim;
    int h = rem / head_dim;
    int d = rem % head_dim;
    int base = (t * num_heads + h) * (2 * head_dim);
    q_out[idx] = q_full[base + d];
    gate_out[idx] = q_full[base + head_dim + d];
}

// Batched causal depthwise conv1d + SiLU over `t = 0..seq_len-1` in ONE kernel launch!
extern "C" __global__ void ssm_conv1d_prefill_silu_f32(
    const float* __restrict__ x_batch,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_weight,
    float* __restrict__ out_batch,
    int seq_len,
    int conv_dim,
    int d_conv
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;

    int hist_len = d_conv - 1;
    float* st = conv_state + (u64)ch * hist_len;
    const float* w = conv_weight + (u64)ch * d_conv;

    // Cache tiny history (d_conv <= 8) in registers across all `seq_len` tokens!
    float hbuf[8];
    for (int k = 0; k < hist_len; ++k) {
        hbuf[k] = st[k];
    }

    for (int t = 0; t < seq_len; ++t) {
        float cur = x_batch[(u64)t * conv_dim + ch];
        float acc = 0.0f;
        for (int k = 0; k < hist_len; ++k) {
            acc += hbuf[k] * w[k];
        }
        acc += cur * w[hist_len];

        for (int k = 0; k + 1 < hist_len; ++k) {
            hbuf[k] = hbuf[k + 1];
        }
        if (hist_len > 0) {
            hbuf[hist_len - 1] = cur;
        }
        out_batch[(u64)t * conv_dim + ch] = acc / (1.0f + expf(-acc));
    }

    for (int k = 0; k < hist_len; ++k) {
        st[k] = hbuf[k];
    }
}

// Batched Qwen3.5 Gated DeltaNet Prefill over `t = 0..seq_len-1` in ONE kernel launch!
// Launch: gridDim.x = num_v_heads, blockDim.x = state_size (128), shared_mem = (3 * state_size) * sizeof(float)
extern "C" __global__ void gated_delta_net_prefill_f32(
    const float* __restrict__ qkv_conv_batch,
    const float* __restrict__ beta_raw_batch,
    const float* __restrict__ alpha_raw_batch,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ ssm_state,
    float* __restrict__ out_batch,
    int seq_len,
    int num_k_heads,
    int num_v_heads,
    int state_size,
    float eps
) {
    extern __shared__ float smem[];
    float* s_q   = smem;
    float* s_k   = smem + state_size;
    float* s_red = smem + 2 * state_size;

    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= num_v_heads || tid >= state_size) return;

    int k_head = h % num_k_heads;
    int key_dim = num_k_heads * state_size;
    int val_dim = num_v_heads * state_size;
    int conv_dim = 2 * key_dim + val_dim;
    int col = tid;
    float inv_sqrt_sv = rsqrtf((float)state_size);
    float dt_h = ssm_dt[h];
    float a_h  = ssm_a[h];
    float* s_head = ssm_state + (u64)h * (u64)state_size * (u64)state_size;

    for (int t = 0; t < seq_len; ++t) {
        const float* qkv_t = qkv_conv_batch + (u64)t * conv_dim;
        const float* q_src = qkv_t + k_head * state_size;
        const float* k_src = qkv_t + key_dim + k_head * state_size;
        const float* v_src = qkv_t + 2 * key_dim + h * state_size;

        float qv = q_src[tid];
        float kv = k_src[tid];

        s_red[tid] = qv * qv;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        float q_scale = rsqrtf(s_red[0] / (float)state_size + eps) * inv_sqrt_sv;
        s_q[tid] = qv * q_scale;
        __syncthreads();

        s_red[tid] = kv * kv;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        float k_scale = rsqrtf(s_red[0] / (float)state_size + eps) * inv_sqrt_sv;
        s_k[tid] = kv * k_scale;
        __syncthreads();

        float beta_val = 1.0f / (1.0f + expf(-beta_raw_batch[(u64)t * num_v_heads + h]));
        float alpha_b  = alpha_raw_batch[(u64)t * num_v_heads + h] + dt_h;
        float alpha_sp = (alpha_b > 20.0f) ? alpha_b : log1pf(expf(alpha_b));
        float g_val    = expf(alpha_sp * a_h);

        float kv_dot = 0.0f;
        for (int i = 0; i < state_size; ++i) {
            kv_dot += s_head[i * state_size + col] * s_k[i];
        }
        float delta_col = (v_src[col] - g_val * kv_dot) * beta_val;

        float attn_col = 0.0f;
        for (int i = 0; i < state_size; ++i) {
            int idx = i * state_size + col;
            float s_new = g_val * s_head[idx] + s_k[i] * delta_col;
            s_head[idx] = s_new;
            attn_col += s_new * s_q[i];
        }
        out_batch[(u64)t * val_dim + h * state_size + col] = attn_col * inv_sqrt_sv;
        __syncthreads();
    }
}

// Batched embed lookup helper: copies token_ids[0..seq_len] into `out[seq_len, dim]` via 2D grid.
extern "C" __global__ void embed_batch_q8_0(const u8* __restrict__ w, const int* __restrict__ token_ids, float* __restrict__ out, int seq_len, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= dim || t >= seq_len) return;
    int tok = token_ids[t];
    int n_blocks = dim / 32;
    int b = i / 32;
    int l = i % 32;
    const u8* blk = w + ((u64)tok * n_blocks + b) * 34ull;
    float d = fp16_to_f32(read_u16_unaligned(blk));
    out[(u64)t * dim + i] = d * (float)(i8)blk[2 + l];
}

extern "C" __global__ void embed_batch_q4_k(const u8* __restrict__ w, const int* __restrict__ token_ids, float* __restrict__ out, int seq_len, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= dim || t >= seq_len) return;
    int tok = token_ids[t];
    int n_blocks = dim / 256;
    int b = i / 256;
    int r = i % 256;
    const u8* blk = w + ((u64)tok * n_blocks + b) * 144ull;
    float d    = fp16_to_f32(read_u16_unaligned(blk));
    float dmin = fp16_to_f32(read_u16_unaligned(blk + 2));
    const u8* scales = blk + 4;
    const u8* qs = blk + 16;
    int group = r / 64;
    int within = r % 64;
    int is = group * 2 + (within >= 32 ? 1 : 0);
    int l = within & 31;
    u8 sc, m;
    get_scale_min_k4(is, scales, &sc, &m);
    u8 byte = qs[group * 32 + l];
    int q = (within < 32) ? (byte & 0x0Fu) : (byte >> 4);
    out[(u64)t * dim + i] = (d * (float)sc) * (float)q - (dmin * (float)m);
}

extern "C" __global__ void embed_batch_q6_k(const u8* __restrict__ w, const int* __restrict__ token_ids, float* __restrict__ out, int seq_len, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= dim || t >= seq_len) return;
    int tok = token_ids[t];
    int n_blocks = dim / 256;
    int b = i / 256;
    int r = i % 256;
    const u8* blk = w + ((u64)tok * n_blocks + b) * 210ull;
    const u8* ql_base = blk;
    const u8* qh_base = blk + 128;
    const i8* sc_base = (const i8*)(blk + 192);
    float d = fp16_to_f32(read_u16_unaligned(blk + 208));
    int half = r / 128;
    int rem = r % 128;
    int quad = rem / 32;
    int l = rem & 31;
    int is = l >> 4;
    const u8* ql = ql_base + half * 64;
    const u8* qh = qh_base + half * 32;
    const i8* sc = sc_base + half * 8;
    int q = 0, sc_idx = 0;
    if (quad == 0) { q = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32; sc_idx = is + 0; }
    else if (quad == 1) { q = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32; sc_idx = is + 2; }
    else if (quad == 2) { q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32; sc_idx = is + 4; }
    else { q = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32; sc_idx = is + 6; }
    out[(u64)t * dim + i] = d * (float)sc[sc_idx] * (float)q;
}

extern "C" __global__ void embed_batch_f16(const u16* __restrict__ w, const int* __restrict__ token_ids, float* __restrict__ out, int seq_len, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= dim || t >= seq_len) return;
    int tok = token_ids[t];
    out[(u64)t * dim + i] = fp16_to_f32(w[(u64)tok * dim + i]);
}

extern "C" __global__ void embed_batch_bf16(const u16* __restrict__ w, const int* __restrict__ token_ids, float* __restrict__ out, int seq_len, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= dim || t >= seq_len) return;
    int tok = token_ids[t];
    out[(u64)t * dim + i] = bf16_to_f32(w[(u64)tok * dim + i]);
}

extern "C" __global__ void embed_batch_f32(const float* __restrict__ w, const int* __restrict__ token_ids, float* __restrict__ out, int seq_len, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= dim || t >= seq_len) return;
    int tok = token_ids[t];
    out[(u64)t * dim + i] = w[(u64)tok * dim + i];
}

// In-place Value Residual mix (ResFormer / modded-nanogpt):
// v[i] = (1 - lambda) * v[i] + lambda * v0[i], where lambda = sigmoid(alpha_ptr[0]).
extern "C" __global__ void value_residual_mix_inplace_f32(
    float* __restrict__ v,
    const float* __restrict__ v0,
    const float* __restrict__ alpha_ptr,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float lam = 1.0f / (1.0f + expf(-alpha_ptr[0]));
        v[i] = (1.0f - lam) * v[i] + lam * v0[i];
    }
}
