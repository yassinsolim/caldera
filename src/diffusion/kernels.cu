// src/diffusion/kernels.cu - RDNA/CUDA diffusion DiT and VAE decoder kernels.
#include "basalt/diffusion/kernels.hpp"

#include <cmath>
#include <cstdint>

namespace basalt::diffusion {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    const int num_warps = blockDim.x / kWarpSize;
    float total = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

__global__ void adaln_zero_k(const float* __restrict__ x,
                             const float* __restrict__ gamma,
                             const float* __restrict__ beta,
                             const float* __restrict__ scale,
                             const float* __restrict__ shift,
                             float* __restrict__ y,
                             int cols, int cond_stride, float eps, bool use_rms) {
    __shared__ float smem[kBlockThreads / kWarpSize];
    const int t = blockIdx.x;
    const float* xr = x + static_cast<size_t>(t) * cols;
    float* yr = y + static_cast<size_t>(t) * cols;

    float mean = 0.0f;
    if (!use_rms) {
        float local_sum = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            local_sum += xr[c];
        }
        mean = block_reduce_sum(local_sum, smem) / static_cast<float>(cols);
    }

    float local_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = xr[c] - mean;
        local_sq += d * d;
    }
    const float var = block_reduce_sum(local_sq, smem) / static_cast<float>(cols);
    const float inv_std = rsqrtf(var + eps);

    const size_t cond_off = static_cast<size_t>(t) * cond_stride;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float n = (xr[c] - mean) * inv_std;
        if (gamma != nullptr) {
            n *= gamma[c];
        }
        if (beta != nullptr) {
            n += beta[c];
        }
        const float sc = (scale != nullptr) ? scale[cond_off + c] : 0.0f;
        const float sh = (shift != nullptr) ? shift[cond_off + c] : 0.0f;
        yr[c] = (1.0f + sc) * n + sh;
    }
}

__global__ void residual_gate_k(float* __restrict__ x,
                                const float* __restrict__ y,
                                const float* __restrict__ gate,
                                size_t total, int cols, int gate_stride) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    x[idx] += gate[static_cast<size_t>(t) * gate_stride + c] * y[idx];
}

__global__ void rope_2d_k(float* __restrict__ qk,
                          int n, int n_heads, int head_dim,
                          int w_patch, float theta) {
    const int half_dim = head_dim >> 1;
    const size_t total_pairs = static_cast<size_t>(n) * n_heads * half_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int p = static_cast<int>(idx % half_dim);
    const size_t th = idx / half_dim;
    const int t = static_cast<int>(th / n_heads);
    const int h = static_cast<int>(th % n_heads);

    const int axis_pairs = half_dim >> 1;
    const int axis_dim = head_dim >> 1;
    const bool is_x = (p >= axis_pairs);
    const int pair_in_axis = is_x ? (p - axis_pairs) : p;
    const float pos = static_cast<float>(is_x ? (t % w_patch) : (t / w_patch));

    const float freq = powf(theta, -2.0f * static_cast<float>(pair_in_axis) / static_cast<float>(axis_dim));
    const float angle = pos * freq;
    float s, c;
    sincosf(angle, &s, &c);

    const size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim + 2 * p;
    const float v0 = qk[base];
    const float v1 = qk[base + 1];
    qk[base]     = v0 * c - v1 * s;
    qk[base + 1] = v0 * s + v1 * c;
}

__global__ void rope_3d_k(float* __restrict__ qk,
                          const float* __restrict__ pos_tyx,
                          int n, int n_heads, int head_dim,
                          int d_t, int d_y, int d_x, float theta) {
    const int half_dim = head_dim >> 1;
    const size_t total_pairs = static_cast<size_t>(n) * n_heads * half_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int p = static_cast<int>(idx % half_dim);
    const size_t th = idx / half_dim;
    const int t = static_cast<int>(th / n_heads);
    const int h = static_cast<int>(th % n_heads);

    const int p_t = d_t >> 1;
    const int p_y = d_y >> 1;

    float pos;
    int pair_in_axis;
    int axis_dim;
    if (p < p_t) {
        pos = pos_tyx[static_cast<size_t>(t) * 3 + 0];
        pair_in_axis = p;
        axis_dim = d_t;
    } else if (p < p_t + p_y) {
        pos = pos_tyx[static_cast<size_t>(t) * 3 + 1];
        pair_in_axis = p - p_t;
        axis_dim = d_y;
    } else {
        pos = pos_tyx[static_cast<size_t>(t) * 3 + 2];
        pair_in_axis = p - p_t - p_y;
        axis_dim = d_x;
    }

    const float freq = powf(theta, -2.0f * static_cast<float>(pair_in_axis) / static_cast<float>(axis_dim));
    const float angle = pos * freq;
    float s, c;
    sincosf(angle, &s, &c);

    const size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim + 2 * p;
    const float v0 = qk[base];
    const float v1 = qk[base + 1];
    qk[base]     = v0 * c - v1 * s;
    qk[base + 1] = v0 * s + v1 * c;
}

template <int D>
__global__ void bidir_attn_k(const float* __restrict__ q,
                             const float* __restrict__ k,
                             const float* __restrict__ v,
                             float* __restrict__ out,
                             int n, int n_heads, float scale) {
    constexpr int BQ = 4;
    constexpr int BK = 16;
    constexpr int V = D / kWarpSize;

    __shared__ float s_k[BK][D];
    __shared__ float s_v[BK][D];

    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int q_idx = blockIdx.x * BQ + warp;
    const int h = blockIdx.y;

    float q_reg[V];
    float acc[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        q_reg[i] = (q_idx < n)
            ? q[(static_cast<size_t>(q_idx) * n_heads + h) * D + lane + i * kWarpSize]
            : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int k_base = 0; k_base < n; k_base += BK) {
        const int tile_k = min(BK, n - k_base);
        const int total_elems = tile_k * D;
        for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
            const int kl = idx / D;
            const int d = idx % D;
            const size_t g_off = (static_cast<size_t>(k_base + kl) * n_heads + h) * D + d;
            s_k[kl][d] = k[g_off];
            s_v[kl][d] = v[g_off];
        }
        __syncthreads();

        if (q_idx < n) {
            for (int kl = 0; kl < tile_k; ++kl) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    dot += q_reg[i] * s_k[kl][lane + i * kWarpSize];
                }
                dot = warp_reduce_sum(dot);
                const float score = dot * scale;
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i <= -1e30f) ? 0.0f : expf(m_i - m_new);
                const float p = expf(score - m_new);
                l_i = l_i * alpha + p;
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    acc[i] = acc[i] * alpha + p * s_v[kl][lane + i * kWarpSize];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < n && l_i > 0.0f) {
        const float inv_l = 1.0f / l_i;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            out[(static_cast<size_t>(q_idx) * n_heads + h) * D + lane + i * kWarpSize] = acc[i] * inv_l;
        }
    }
}

__global__ void groupnorm_silu_k(const float* __restrict__ x,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta,
                                 float* __restrict__ y,
                                 int channels, int spatial, int c_per_group,
                                 float eps, bool apply_silu) {
    __shared__ float smem[kBlockThreads / kWarpSize];
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    const int c_start = g * c_per_group;
    const size_t group_elems = static_cast<size_t>(c_per_group) * spatial;
    const size_t base = (static_cast<size_t>(b) * channels + c_start) * spatial;

    float local_sum = 0.0f;
    for (size_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        local_sum += x[base + i];
    }
    const float mean = block_reduce_sum(local_sum, smem) / static_cast<float>(group_elems);

    float local_sq = 0.0f;
    for (size_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        const float d = x[base + i] - mean;
        local_sq += d * d;
    }
    const float var = block_reduce_sum(local_sq, smem) / static_cast<float>(group_elems);
    const float inv_std = rsqrtf(var + eps);

    for (size_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        const int c = c_start + static_cast<int>(i / spatial);
        float val = (x[base + i] - mean) * inv_std;
        if (gamma != nullptr) val *= gamma[c];
        if (beta != nullptr)  val += beta[c];
        if (apply_silu) {
            val = val / (1.0f + expf(-val));
        }
        y[base + i] = val;
    }
}

__global__ void upsample2d_nearest_k(const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int h_in, int w_in,
                                     int h_out, int w_out,
                                     int scale_h, int scale_w,
                                     size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int ow = static_cast<int>(idx % w_out);
    const size_t tmp = idx / w_out;
    const int oh = static_cast<int>(tmp % h_out);
    const size_t bc = tmp / h_out;

    const int ih = oh / scale_h;
    const int iw = ow / scale_w;
    y[idx] = x[(bc * h_in + ih) * w_in + iw];
}

__global__ void im2col_2d_k(const float* __restrict__ x,
                            float* __restrict__ col,
                            int batch, int c_in, int h_in, int w_in,
                            int kh, int kw, int pad_h, int pad_w,
                            int stride_h, int stride_w, int dil_h, int dil_w,
                            int h_out, int w_out) {
    const size_t num_cols = static_cast<size_t>(batch) * h_out * w_out;
    const size_t num_rows = static_cast<size_t>(c_in) * kh * kw;
    const size_t total = num_rows * num_cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t row = idx / num_cols;
    const size_t col_idx = idx % num_cols;

    const int ow = static_cast<int>(col_idx % w_out);
    const size_t b_oh = col_idx / w_out;
    const int oh = static_cast<int>(b_oh % h_out);
    const int b = static_cast<int>(b_oh / h_out);

    const int sk = static_cast<int>(row % kw);
    const size_t c_rk = row / kw;
    const int rk = static_cast<int>(c_rk % kh);
    const int c = static_cast<int>(c_rk / kh);

    const int ih = oh * stride_h - pad_h + rk * dil_h;
    const int iw = ow * stride_w - pad_w + sk * dil_w;

    float val = 0.0f;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
        val = x[((static_cast<size_t>(b) * c_in + c) * h_in + ih) * w_in + iw];
    }
    col[idx] = val;
}

}  // namespace

void launch_adaln_zero(const float* x, const float* gamma, const float* beta,
                       const float* scale, const float* shift, float* y,
                       int n, int cols, int cond_stride, float eps, bool use_rms,
                       cudaStream_t s) {
    if (n <= 0 || cols <= 0) return;
    adaln_zero_k<<<n, kBlockThreads, 0, s>>>(x, gamma, beta, scale, shift, y,
                                             cols, cond_stride, eps, use_rms);
}

void launch_residual_gate(float* x, const float* y, const float* gate,
                          int n, int cols, int gate_stride, cudaStream_t s) {
    if (n <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n) * cols;
    const int blocks = static_cast<int>((total + kBlockThreads - 1) / kBlockThreads);
    residual_gate_k<<<blocks, kBlockThreads, 0, s>>>(x, y, gate, total, cols, gate_stride);
}

void launch_rope_2d(float* qk, int n, int n_heads, int head_dim,
                    int w_patch, float theta, cudaStream_t s) {
    if (n <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const size_t total_pairs = static_cast<size_t>(n) * n_heads * (head_dim >> 1);
    const int blocks = static_cast<int>((total_pairs + kBlockThreads - 1) / kBlockThreads);
    rope_2d_k<<<blocks, kBlockThreads, 0, s>>>(qk, n, n_heads, head_dim, w_patch, theta);
}

void launch_rope_3d(float* qk, const float* pos_tyx, int n, int n_heads, int head_dim,
                    int d_t, int d_y, int d_x, float theta, cudaStream_t s) {
    if (n <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const size_t total_pairs = static_cast<size_t>(n) * n_heads * (head_dim >> 1);
    const int blocks = static_cast<int>((total_pairs + kBlockThreads - 1) / kBlockThreads);
    rope_3d_k<<<blocks, kBlockThreads, 0, s>>>(qk, pos_tyx, n, n_heads, head_dim,
                                               d_t, d_y, d_x, theta);
}

void launch_bidir_attn(const float* q, const float* k, const float* v, float* out,
                       int n, int n_heads, int head_dim, float scale, cudaStream_t s) {
    if (n <= 0 || n_heads <= 0) return;
    constexpr int BQ = 4;
    const dim3 grid((n + BQ - 1) / BQ, n_heads);
    const dim3 block(BQ * kWarpSize);
    if (head_dim == 64) {
        bidir_attn_k<64><<<grid, block, 0, s>>>(q, k, v, out, n, n_heads, scale);
    } else if (head_dim == 128) {
        bidir_attn_k<128><<<grid, block, 0, s>>>(q, k, v, out, n, n_heads, scale);
    }
}

void launch_groupnorm_silu(const float* x, const float* gamma, const float* beta, float* y,
                           int batch, int channels, int height, int width,
                           int num_groups, float eps, bool apply_silu, cudaStream_t s) {
    if (batch <= 0 || channels <= 0 || height <= 0 || width <= 0 || num_groups <= 0) return;
    const int c_per_group = channels / num_groups;
    const int spatial = height * width;
    const dim3 grid(num_groups, batch);
    groupnorm_silu_k<<<grid, kBlockThreads, 0, s>>>(x, gamma, beta, y,
                                                    channels, spatial, c_per_group,
                                                    eps, apply_silu);
}

void launch_upsample2d_nearest(const float* x, float* y,
                               int batch, int channels, int h_in, int w_in,
                               int scale_h, int scale_w, cudaStream_t s) {
    if (batch <= 0 || channels <= 0 || h_in <= 0 || w_in <= 0) return;
    const int h_out = h_in * scale_h;
    const int w_out = w_in * scale_w;
    const size_t total = static_cast<size_t>(batch) * channels * h_out * w_out;
    const int blocks = static_cast<int>((total + kBlockThreads - 1) / kBlockThreads);
    upsample2d_nearest_k<<<blocks, kBlockThreads, 0, s>>>(x, y, h_in, w_in, h_out, w_out,
                                                          scale_h, scale_w, total);
}

void launch_im2col_2d(const float* x, float* col,
                      int batch, int c_in, int h_in, int w_in,
                      int kh, int kw, int pad_h, int pad_w,
                      int stride_h, int stride_w, int dil_h, int dil_w,
                      cudaStream_t s) {
    if (batch <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0) return;
    const int h_out = (h_in + 2 * pad_h - dil_h * (kh - 1) - 1) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - dil_w * (kw - 1) - 1) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return;
    const size_t total = static_cast<size_t>(c_in) * kh * kw * batch * h_out * w_out;
    const int blocks = static_cast<int>((total + kBlockThreads - 1) / kBlockThreads);
    im2col_2d_k<<<blocks, kBlockThreads, 0, s>>>(x, col, batch, c_in, h_in, w_in,
                                                 kh, kw, pad_h, pad_w,
                                                 stride_h, stride_w, dil_h, dil_w,
                                                 h_out, w_out);
}

}  // namespace basalt::diffusion
