// src/models/nemotron_h/kernels/mamba2.cu - Mamba-2 SSM + ungated ReLU^2 kernels for Nemotron-H / Nemotron-3.
#include "basalt/models/nemotron_h/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::nemotron_h {
namespace {

constexpr int kThreads = 256;
constexpr int kScanWarps = 4;  // 128 threads per block

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotron_h ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// One thread per channel c in [0, conv_dim), walking all rows sequentially so conv_state is read once,
// updated in registers, and written back once without cross-block races.
__global__ void __launch_bounds__(kThreads)
    mamba2_conv_prep_kernel(const float* __restrict__ x_B_C_in, float* __restrict__ x_B_C_out,
                            float* __restrict__ conv_state, const float* __restrict__ conv_weight,
                            const float* __restrict__ conv_bias, int rows, int conv_dim) {
    const int c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= conv_dim) return;

    const float* w = conv_weight + (size_t) c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const float b = conv_bias ? conv_bias[c] : 0.0f;

    float s0 = conv_state[0 * (size_t) conv_dim + c];
    float s1 = conv_state[1 * (size_t) conv_dim + c];
    float s2 = conv_state[2 * (size_t) conv_dim + c];

    for (int r = 0; r < rows; ++r) {
        const size_t idx = (size_t) r * conv_dim + c;
        const float x = x_B_C_in[idx];
        const float acc = b + w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        x_B_C_out[idx] = siluf(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[0 * (size_t) conv_dim + c] = s0;
    conv_state[1 * (size_t) conv_dim + c] = s1;
    conv_state[2 * (size_t) conv_dim + c] = s2;
}

__global__ void __launch_bounds__(kThreads)
    mamba2_dt_da_kernel(const float* __restrict__ dt_in, const float* __restrict__ dt_bias,
                        const float* __restrict__ A_log, float* __restrict__ dt_out, float* __restrict__ dA_out,
                        int rows, int H_m, float dt_min, float dt_max) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    const int total = rows * H_m;
    if (idx >= total) return;

    const int h = idx % H_m;
    float dt = softplusf(dt_in[idx] + (dt_bias ? dt_bias[h] : 0.0f));
    if (dt_min <= dt_max) dt = fminf(fmaxf(dt, dt_min), dt_max);
    dt_out[idx] = dt;
    dA_out[idx] = expf(-expf(A_log[h]) * dt);
}

// Warp-per-(h, d) SSM scan over S[H_m, D_m, N_ssm] with N_ssm = 128 (4 floats per lane in a 32-lane warp).
__global__ void __launch_bounds__(kScanWarps * 32)
    mamba2_scan_kernel(const float* __restrict__ x_B_C, const float* __restrict__ dt, const float* __restrict__ dA,
                       const float* __restrict__ D, float* __restrict__ S, float* __restrict__ y, int rows, int H_m,
                       int D_m, int n_groups, int N_ssm) {
    const int warp_id = blockIdx.x * kScanWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int d_inner = H_m * D_m;
    if (warp_id >= d_inner) return;

    const int h = warp_id / D_m;
    const int d = warp_id % D_m;
    const int heads_per_group = H_m / n_groups;
    const int g = h / heads_per_group;
    const int conv_dim = d_inner + 2 * n_groups * N_ssm;

    float* s_ptr = S + ((size_t) h * D_m + d) * N_ssm;
    float s[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int n = lane + 32 * k;
        s[k] = n < N_ssm ? s_ptr[n] : 0.0f;
    }

    const float D_val = D ? D[h] : 0.0f;
    const int b_off = d_inner + g * N_ssm;
    const int c_off = d_inner + n_groups * N_ssm + g * N_ssm;

    for (int r = 0; r < rows; ++r) {
        const float* row_xbc = x_B_C + (size_t) r * conv_dim;
        const float dt_v = dt[(size_t) r * H_m + h];
        const float dA_v = dA[(size_t) r * H_m + h];
        const float x_v = row_xbc[warp_id];
        const float dt_x = dt_v * x_v;

        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n = lane + 32 * k;
            if (n < N_ssm) {
                const float b_v = row_xbc[b_off + n];
                const float c_v = row_xbc[c_off + n];
                s[k] = dA_v * s[k] + dt_x * b_v;
                acc += s[k] * c_v;
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(size_t) r * d_inner + warp_id] = acc + D_val * x_v;
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int n = lane + 32 * k;
        if (n < N_ssm) s_ptr[n] = s[k];
    }
}

// One block per (row, group): y_out = rmsnorm_group(y_in * silu(gate), group_size, eps) * norm_weight.
__global__ void __launch_bounds__(kThreads)
    mamba2_gated_group_rmsnorm_kernel(const float* __restrict__ y_in, const float* __restrict__ gate,
                                      const float* __restrict__ norm_weight, float* __restrict__ y_out, int d_inner,
                                      int n_groups, int group_size, float eps) {
    const int r = blockIdx.x / n_groups;
    const int g = blockIdx.x % n_groups;
    const int g_base = g * group_size;
    const size_t row_off = (size_t) r * d_inner + g_base;

    constexpr int kMaxReg = 8;  // covers group_size up to 2048 without re-reading y_in/gate
    float vals[kMaxReg];
    float sq = 0.0f;

    int reg_idx = 0;
    for (int i = threadIdx.x; i < group_size; i += kThreads) {
        const float v = y_in[row_off + i] * siluf(gate[row_off + i]);
        sq += v * v;
        if (reg_idx < kMaxReg) vals[reg_idx++] = v;
    }

    const float inv_rms = rsqrtf(block_sum(sq) / (float) group_size + eps);

    reg_idx = 0;
    for (int i = threadIdx.x; i < group_size; i += kThreads) {
        const float v = (reg_idx < kMaxReg) ? vals[reg_idx++] : (y_in[row_off + i] * siluf(gate[row_off + i]));
        y_out[row_off + i] = v * inv_rms * norm_weight[g_base + i];
    }
}

__global__ void __launch_bounds__(kThreads)
    relu2_ungated_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n) {
        const float v = fmaxf(0.0f, x[i]);
        y[i] = v * v;
    }
}

}  // namespace

void mamba2_conv_prep(const float* x_B_C_in, float* x_B_C_out, float* conv_state, const float* conv_weight,
                      const float* conv_bias, const float* dt_in, const float* dt_bias, const float* A_log,
                      float* dt_out, float* dA_out, int rows, int H_m, int D_m, int n_groups, int N_ssm,
                      float dt_min, float dt_max, void* stream) {
    if (rows <= 0 || H_m <= 0 || D_m <= 0 || n_groups <= 0 || N_ssm <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int conv_dim = H_m * D_m + 2 * n_groups * N_ssm;
    const int conv_blocks = (conv_dim + kThreads - 1) / kThreads;
    mamba2_conv_prep_kernel<<<conv_blocks, kThreads, 0, s>>>(x_B_C_in, x_B_C_out, conv_state, conv_weight, conv_bias,
                                                             rows, conv_dim);
    check("mamba2_conv_prep_kernel");

    const int dt_total = rows * H_m;
    const int dt_blocks = (dt_total + kThreads - 1) / kThreads;
    mamba2_dt_da_kernel<<<dt_blocks, kThreads, 0, s>>>(dt_in, dt_bias, A_log, dt_out, dA_out, rows, H_m, dt_min,
                                                       dt_max);
    check("mamba2_dt_da_kernel");
}

void mamba2_scan(const float* x_B_C, const float* dt, const float* dA, const float* D, float* S, float* y, int rows,
                 int H_m, int D_m, int n_groups, int N_ssm, void* stream) {
    if (rows <= 0 || H_m <= 0 || D_m <= 0 || n_groups <= 0 || N_ssm <= 0) return;
    if (N_ssm > 128 || (H_m % n_groups) != 0)
        throw std::invalid_argument("nemotron_h mamba2_scan: requires N_ssm <= 128 and H_m % n_groups == 0");
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int d_inner = H_m * D_m;
    const int blocks = (d_inner + kScanWarps - 1) / kScanWarps;
    mamba2_scan_kernel<<<blocks, kScanWarps * 32, 0, s>>>(x_B_C, dt, dA, D, S, y, rows, H_m, D_m, n_groups, N_ssm);
    check("mamba2_scan_kernel");
}

void mamba2_gated_group_rmsnorm(const float* y_in, const float* gate, const float* norm_weight, float* y_out, int rows,
                                int d_inner, int n_groups, float eps, void* stream) {
    if (rows <= 0 || d_inner <= 0 || n_groups <= 0) return;
    if ((d_inner % n_groups) != 0)
        throw std::invalid_argument("nemotron_h mamba2_gated_group_rmsnorm: d_inner must be divisible by n_groups");
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int group_size = d_inner / n_groups;
    const int blocks = rows * n_groups;
    mamba2_gated_group_rmsnorm_kernel<<<blocks, kThreads, 0, s>>>(y_in, gate, norm_weight, y_out, d_inner, n_groups,
                                                                  group_size, eps);
    check("mamba2_gated_group_rmsnorm_kernel");
}

void relu2_ungated(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    relu2_ungated_kernel<<<blocks, kThreads, 0, s>>>(x, y, n);
    check("relu2_ungated_kernel");
}

}  // namespace basalt::models::nemotron_h
