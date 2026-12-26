// include/basalt/diffusion/kernels.hpp - RDNA/CUDA diffusion DiT and VAE decoder kernels.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/gpu/runtime.hpp"
#if !defined(BASALT_BACKEND_HIP)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace basalt::diffusion {

/// AdaLN-Zero normalization + FiLM modulation:
///   norm(x[t]) = (use_rms ? x[t] / sqrt(mean(x[t]^2) + eps)
///                         : (x[t] - mean(x[t])) / sqrt(var(x[t]) + eps))
///   if gamma != nullptr: norm(x[t]) *= gamma
///   if beta  != nullptr: norm(x[t]) += beta
///   y[t][c] = (1.0f + scale[t * cond_stride + c]) * norm(x[t])[c] + shift[t * cond_stride + c]
/// `cond_stride` is 0 for broadcast [cols] conditioning, or `cols` for per-token [n, cols].
void launch_adaln_zero(const float* x, const float* gamma, const float* beta,
                       const float* scale, const float* shift, float* y,
                       int n, int cols, int cond_stride, float eps, bool use_rms,
                       cudaStream_t s);

/// Residual gate: x[t][c] += gate[t * gate_stride + c] * y[t][c].
/// `gate_stride` is 0 for broadcast [cols], or `cols` for per-token [n, cols].
void launch_residual_gate(float* x, const float* y, const float* gate,
                          int n, int cols, int gate_stride, cudaStream_t s);

/// 2D axial rotary position embeddings over a (h_patch, w_patch) latent grid.
/// `qk` is [n, n_heads, head_dim] where n = h_patch * w_patch (or n <= h_patch * w_patch).
/// First head_dim/2 dims rotate by y = t / w_patch, second head_dim/2 dims rotate by x = t % w_patch.
void launch_rope_2d(float* qk, int n, int n_heads, int head_dim,
                    int w_patch, float theta, cudaStream_t s);

/// 3D rotary position embeddings over (t, y, x) integer/float positions `pos_tyx` [n, 3].
/// `qk` is [n, n_heads, head_dim], with axis dimensions d_t + d_y + d_x == head_dim (each even).
void launch_rope_3d(float* qk, const float* pos_tyx, int n, int n_heads, int head_dim,
                    int d_t, int d_y, int d_x, float theta, cudaStream_t s);

/// Bidirectional full attention with FP32 online softmax.
/// `q`, `k`, `v`, `out` are [n, n_heads, head_dim]. Supports head_dim == 64 or 128, arbitrary n_heads.
void launch_bidir_attn(const float* q, const float* k, const float* v, float* out,
                       int n, int n_heads, int head_dim, float scale, cudaStream_t s);

/// GroupNorm (+ optional SiLU) for NCHW tensor [batch, channels, height, width].
/// `gamma` and `beta` are [channels] (may be nullptr).
void launch_groupnorm_silu(const float* x, const float* gamma, const float* beta, float* y,
                           int batch, int channels, int height, int width,
                           int num_groups, float eps, bool apply_silu, cudaStream_t s);

/// Nearest-neighbor 2D upsampling for NCHW tensor [batch, channels, h_in, w_in] -> [batch, channels, h_in*scale_h, w_in*scale_w].
void launch_upsample2d_nearest(const float* x, float* y,
                               int batch, int channels, int h_in, int w_in,
                               int scale_h, int scale_w, cudaStream_t s);

/// 2D im2col for NCHW tensor [batch, c_in, h_in, w_in] -> col [c_in * kh * kw, batch * h_out * w_out].
void launch_im2col_2d(const float* x, float* col,
                      int batch, int c_in, int h_in, int w_in,
                      int kh, int kw, int pad_h, int pad_w,
                      int stride_h, int stride_w, int dil_h, int dil_w,
                      cudaStream_t s);

}  // namespace basalt::diffusion
