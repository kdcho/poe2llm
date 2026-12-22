// Milestone 1 smoke-test & foundational forward CUDA kernels.
// Compiled via NVRTC targeting the active GPU compute capability (e.g. sm_120).

extern "C" __global__ void vec_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

// Row-wise RMSNorm: one block per row, parallel reduction across hidden_dim.
// out[r, i] = (x[r, i] / sqrt(mean(x[r, :]^2) + eps)) * weight[i]
extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int hidden_dim,
    float eps
) {
    extern __shared__ float smem[];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    const float* x_row = x + (long long)row * hidden_dim;
    float* out_row = out + (long long)row * hidden_dim;

    float local_sum = 0.0f;
    for (int i = tid; i < hidden_dim; i += stride) {
        float v = x_row[i];
        local_sum += v * v;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / (float)hidden_dim + eps);

    for (int i = tid; i < hidden_dim; i += stride) {
        out_row[i] = x_row[i] * inv_rms * weight[i];
    }
}
