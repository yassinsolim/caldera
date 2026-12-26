// include/basalt/models/nemotron_h/kernels.hpp - Mamba-2 SSM and ungated ReLU^2 kernels for Nemotron-H and Nemotron-3.
//
// All activations are FP32 row-major ([rows][width]) in device memory unless noted otherwise.
#pragma once

#include <cstdint>

namespace basalt::models::nemotron_h {

/// Causal depthwise 1D convolution (conv_kernel = 4) with optional bias + SiLU on x_B_C, updating conv_state[3][conv_dim]
/// in place for 1-row decode or multi-row prefill, plus dt = clamp(softplus(dt_in + dt_bias), dt_min, dt_max) and
/// dA = exp(-exp(A_log) * dt).
///
/// conv_dim = H_m * D_m + 2 * n_groups * N_ssm.
/// x_B_C_in:    [rows, conv_dim]
/// x_B_C_out:   [rows, conv_dim] (may alias x_B_C_in)
/// conv_state:  [3, conv_dim] (oldest tap at row 0, newest at row 2; updated in place)
/// conv_weight: [conv_dim, 4]
/// conv_bias:   [conv_dim] (nullable)
/// dt_in:       [rows, H_m]
/// dt_bias:     [H_m] (nullable)
/// A_log:       [H_m]
/// dt_out:      [rows, H_m]
/// dA_out:      [rows, H_m]
void mamba2_conv_prep(const float* x_B_C_in, float* x_B_C_out, float* conv_state, const float* conv_weight,
                      const float* conv_bias, const float* dt_in, const float* dt_bias, const float* A_log,
                      float* dt_out, float* dA_out, int rows, int H_m, int D_m, int n_groups, int N_ssm,
                      float dt_min, float dt_max, void* stream);

/// Warp-per-(head, d_m) FP32 SSM scan over state S[H_m, D_m, N_ssm] (N_ssm = 128, 4 floats/lane).
/// Supports 1-row decode and multi-row prefill with state continuity:
///   S = dA * S + (dt * x) * B
///   y = dot(S, C) + D * x
/// where (H_m / n_groups) heads share each (B_g, C_g) group.
///
/// x_B_C: [rows, H_m * D_m + 2 * n_groups * N_ssm]
/// dt:    [rows, H_m]
/// dA:    [rows, H_m]
/// D:     [H_m] (nullable)
/// S:     [H_m, D_m, N_ssm] (updated in place)
/// y:     [rows, H_m * D_m]
void mamba2_scan(const float* x_B_C, const float* dt, const float* dA, const float* D, float* S, float* y, int rows,
                 int H_m, int D_m, int n_groups, int N_ssm, void* stream);

/// Gated per-group RMSNorm:
///   y_tmp = y_in * silu(gate)
///   y_out = rmsnorm_group(y_tmp, group_size = d_inner / n_groups, eps) * norm_weight
///
/// y_in, gate, y_out: [rows, d_inner] (y_out may alias y_in)
/// norm_weight:       [d_inner]
void mamba2_gated_group_rmsnorm(const float* y_in, const float* gate, const float* norm_weight, float* y_out, int rows,
                                int d_inner, int n_groups, float eps, void* stream);

/// Ungated squared-ReLU: y[i] = max(0, x[i])^2 over n elements (y may alias x).
void relu2_ungated(const float* x, float* y, int64_t n, void* stream);

}  // namespace basalt::models::nemotron_h
