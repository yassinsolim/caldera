// tests/models/nemotron_h/mamba2_parity_test.cu - CPU-vs-GPU parity for Mamba-2 + ReLU^2 kernels and
// hybrid_override_pattern parsing for Nemotron-H / Nemotron-3 models.
#include "basalt/models/nemotron_h/kernels.hpp"
#include "models/nemotron_h/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::nemotron_h;

float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }
float softplus_cpu(float x) { return x > 20.0f ? x : std::log1pf(std::exp(x)); }

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
float randf(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    const float u = (float) (lcg(s) >> 8) / (float) (1u << 24);
    return lo + (hi - lo) * u;
}

template <typename T>
T* dev_alloc(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

template <typename T>
std::vector<T> dev_read(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

bool test_conv_prep_and_scan() {
    const int H_m = 16;
    const int D_m = 32;
    const int n_groups = 4;
    const int N_ssm = 128;
    const int d_inner = H_m * D_m;
    const int conv_dim = d_inner + 2 * n_groups * N_ssm;
    const int rows_prefill = 5;
    const int rows_decode = 1;
    const int total_rows = rows_prefill + rows_decode;
    const float dt_min = 0.001f;
    const float dt_max = 10.0f;

    uint32_t rng = 42u;
    std::vector<float> h_xbc_all((size_t) total_rows * conv_dim);
    std::vector<float> h_dt_all((size_t) total_rows * H_m);
    for (float& v : h_xbc_all) v = randf(rng, -0.8f, 0.8f);
    for (float& v : h_dt_all) v = randf(rng, -1.5f, 1.5f);

    std::vector<float> h_conv_w((size_t) conv_dim * 4);
    std::vector<float> h_conv_b(conv_dim);
    std::vector<float> h_conv_state_init((size_t) 3 * conv_dim);
    for (float& v : h_conv_w) v = randf(rng, -0.5f, 0.5f);
    for (float& v : h_conv_b) v = randf(rng, -0.2f, 0.2f);
    for (float& v : h_conv_state_init) v = randf(rng, -0.5f, 0.5f);

    std::vector<float> h_dt_bias(H_m), h_a_log(H_m), h_D(H_m);
    for (int h = 0; h < H_m; ++h) {
        h_dt_bias[h] = randf(rng, -0.5f, 0.5f);
        h_a_log[h] = randf(rng, -2.0f, 0.5f);
        h_D[h] = randf(rng, 0.1f, 1.0f);
    }
    std::vector<float> h_S_init((size_t) H_m * D_m * N_ssm);
    for (float& v : h_S_init) v = randf(rng, -0.1f, 0.1f);

    // CPU reference over all 6 rows sequentially.
    std::vector<float> cpu_xbc_out((size_t) total_rows * conv_dim);
    std::vector<float> cpu_dt_out((size_t) total_rows * H_m);
    std::vector<float> cpu_da_out((size_t) total_rows * H_m);
    std::vector<float> cpu_y((size_t) total_rows * d_inner);
    std::vector<float> cpu_conv_state = h_conv_state_init;
    std::vector<float> cpu_S = h_S_init;

    for (int r = 0; r < total_rows; ++r) {
        for (int c = 0; c < conv_dim; ++c) {
            const float x = h_xbc_all[(size_t) r * conv_dim + c];
            const float s0 = cpu_conv_state[0 * conv_dim + c];
            const float s1 = cpu_conv_state[1 * conv_dim + c];
            const float s2 = cpu_conv_state[2 * conv_dim + c];
            const float* w = &h_conv_w[(size_t) c * 4];
            const float acc = h_conv_b[c] + w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * x;
            cpu_xbc_out[(size_t) r * conv_dim + c] = silu_cpu(acc);
            cpu_conv_state[0 * conv_dim + c] = s1;
            cpu_conv_state[1 * conv_dim + c] = s2;
            cpu_conv_state[2 * conv_dim + c] = x;
        }
        for (int h = 0; h < H_m; ++h) {
            float dt = softplus_cpu(h_dt_all[(size_t) r * H_m + h] + h_dt_bias[h]);
            dt = std::min(std::max(dt, dt_min), dt_max);
            cpu_dt_out[(size_t) r * H_m + h] = dt;
            cpu_da_out[(size_t) r * H_m + h] = std::exp(-std::exp(h_a_log[h]) * dt);
        }
        const int heads_per_group = H_m / n_groups;
        for (int h = 0; h < H_m; ++h) {
            const int g = h / heads_per_group;
            const float dt_v = cpu_dt_out[(size_t) r * H_m + h];
            const float da_v = cpu_da_out[(size_t) r * H_m + h];
            const float* B = &cpu_xbc_out[(size_t) r * conv_dim + d_inner + g * N_ssm];
            const float* C = &cpu_xbc_out[(size_t) r * conv_dim + d_inner + n_groups * N_ssm + g * N_ssm];
            for (int d = 0; d < D_m; ++d) {
                const float x_v = cpu_xbc_out[(size_t) r * conv_dim + h * D_m + d];
                float* S_hd = &cpu_S[((size_t) h * D_m + d) * N_ssm];
                float acc = 0.0f;
                for (int n = 0; n < N_ssm; ++n) {
                    S_hd[n] = da_v * S_hd[n] + (dt_v * x_v) * B[n];
                    acc += S_hd[n] * C[n];
                }
                cpu_y[(size_t) r * d_inner + h * D_m + d] = acc + h_D[h] * x_v;
            }
        }
    }

    // GPU: run prefill (5 rows) then decode (1 row) with state continuity.
    float* d_xbc_in = dev_alloc(h_xbc_all);
    float* d_xbc_out = dev_alloc(std::vector<float>(h_xbc_all.size(), 0.0f));
    float* d_conv_state = dev_alloc(h_conv_state_init);
    float* d_conv_w = dev_alloc(h_conv_w);
    float* d_conv_b = dev_alloc(h_conv_b);
    float* d_dt_in = dev_alloc(h_dt_all);
    float* d_dt_bias = dev_alloc(h_dt_bias);
    float* d_a_log = dev_alloc(h_a_log);
    float* d_dt_out = dev_alloc(std::vector<float>(h_dt_all.size(), 0.0f));
    float* d_da_out = dev_alloc(std::vector<float>(h_dt_all.size(), 0.0f));
    float* d_D = dev_alloc(h_D);
    float* d_S = dev_alloc(h_S_init);
    float* d_y = dev_alloc(std::vector<float>(cpu_y.size(), 0.0f));

    mamba2_conv_prep(d_xbc_in, d_xbc_out, d_conv_state, d_conv_w, d_conv_b, d_dt_in, d_dt_bias, d_a_log, d_dt_out,
                     d_da_out, rows_prefill, H_m, D_m, n_groups, N_ssm, dt_min, dt_max, nullptr);
    mamba2_scan(d_xbc_out, d_dt_out, d_da_out, d_D, d_S, d_y, rows_prefill, H_m, D_m, n_groups, N_ssm, nullptr);

    mamba2_conv_prep(d_xbc_in + (size_t) rows_prefill * conv_dim, d_xbc_out + (size_t) rows_prefill * conv_dim,
                     d_conv_state, d_conv_w, d_conv_b, d_dt_in + (size_t) rows_prefill * H_m, d_dt_bias, d_a_log,
                     d_dt_out + (size_t) rows_prefill * H_m, d_da_out + (size_t) rows_prefill * H_m, rows_decode, H_m,
                     D_m, n_groups, N_ssm, dt_min, dt_max, nullptr);
    mamba2_scan(d_xbc_out + (size_t) rows_prefill * conv_dim, d_dt_out + (size_t) rows_prefill * H_m,
                d_da_out + (size_t) rows_prefill * H_m, d_D, d_S, d_y + (size_t) rows_prefill * d_inner, rows_decode,
                H_m, D_m, n_groups, N_ssm, nullptr);
    cudaDeviceSynchronize();

    const float err_xbc = max_abs_err(cpu_xbc_out, dev_read(d_xbc_out, cpu_xbc_out.size()));
    const float err_dt = max_abs_err(cpu_dt_out, dev_read(d_dt_out, cpu_dt_out.size()));
    const float err_da = max_abs_err(cpu_da_out, dev_read(d_da_out, cpu_da_out.size()));
    const float err_cs = max_abs_err(cpu_conv_state, dev_read(d_conv_state, cpu_conv_state.size()));
    const float err_S = max_abs_err(cpu_S, dev_read(d_S, cpu_S.size()));
    const float err_y = max_abs_err(cpu_y, dev_read(d_y, cpu_y.size()));

    std::printf("conv_prep+scan max_err: xbc=%.3e dt=%.3e dA=%.3e conv_state=%.3e S=%.3e y=%.3e\n", err_xbc, err_dt,
                err_da, err_cs, err_S, err_y);

    cudaFree(d_xbc_in);
    cudaFree(d_xbc_out);
    cudaFree(d_conv_state);
    cudaFree(d_conv_w);
    cudaFree(d_conv_b);
    cudaFree(d_dt_in);
    cudaFree(d_dt_bias);
    cudaFree(d_a_log);
    cudaFree(d_dt_out);
    cudaFree(d_da_out);
    cudaFree(d_D);
    cudaFree(d_S);
    cudaFree(d_y);

    return err_xbc < 1e-4f && err_dt < 1e-4f && err_da < 1e-4f && err_cs < 1e-4f && err_S < 1e-4f && err_y < 1e-4f;
}

bool test_gated_group_rmsnorm_and_relu2() {
    const int rows = 4;
    const int d_inner = 4096;
    const int n_groups = 8;
    const int group_size = d_inner / n_groups;
    const float eps = 1e-5f;

    uint32_t rng = 1337u;
    std::vector<float> h_y((size_t) rows * d_inner);
    std::vector<float> h_gate((size_t) rows * d_inner);
    std::vector<float> h_w(d_inner);
    for (float& v : h_y) v = randf(rng, -1.5f, 1.5f);
    for (float& v : h_gate) v = randf(rng, -2.0f, 2.0f);
    for (float& v : h_w) v = randf(rng, 0.5f, 1.5f);

    std::vector<float> cpu_norm((size_t) rows * d_inner);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * group_size;
            double sq = 0.0;
            for (int i = 0; i < group_size; ++i) {
                const float v = h_y[(size_t) r * d_inner + base + i] * silu_cpu(h_gate[(size_t) r * d_inner + base + i]);
                cpu_norm[(size_t) r * d_inner + base + i] = v;
                sq += (double) v * (double) v;
            }
            const float inv = 1.0f / std::sqrt((float) (sq / group_size) + eps);
            for (int i = 0; i < group_size; ++i) {
                cpu_norm[(size_t) r * d_inner + base + i] *= inv * h_w[base + i];
            }
        }
    }

    float* d_y = dev_alloc(h_y);
    float* d_gate = dev_alloc(h_gate);
    float* d_w = dev_alloc(h_w);
    float* d_out = dev_alloc(std::vector<float>(cpu_norm.size(), 0.0f));
    mamba2_gated_group_rmsnorm(d_y, d_gate, d_w, d_out, rows, d_inner, n_groups, eps, nullptr);
    cudaDeviceSynchronize();
    const float err_norm = max_abs_err(cpu_norm, dev_read(d_out, cpu_norm.size()));

    // relu2_ungated parity
    std::vector<float> cpu_relu2(h_y.size());
    for (size_t i = 0; i < h_y.size(); ++i) {
        const float v = std::max(0.0f, h_y[i]);
        cpu_relu2[i] = v * v;
    }
    relu2_ungated(d_y, d_out, (int64_t) h_y.size(), nullptr);
    cudaDeviceSynchronize();
    const float err_relu2 = max_abs_err(cpu_relu2, dev_read(d_out, cpu_relu2.size()));

    std::printf("gated_group_rmsnorm max_err=%.3e relu2_ungated max_err=%.3e\n", err_norm, err_relu2);

    cudaFree(d_y);
    cudaFree(d_gate);
    cudaFree(d_w);
    cudaFree(d_out);
    return err_norm < 1e-4f && err_relu2 < 1e-4f;
}

bool test_pattern_parsing() {
    std::vector<Block> blocks;
    int n_ssm = 0, n_attn = 0, n_moe = 0;
    std::string err;

    // 1. Nemotron-H-8B (52 layers: 24 M, 4 *, 24 -)
    const std::string p_8b = "M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-";
    if (!parse_pattern(p_8b, blocks, n_ssm, n_attn, n_moe, err) || blocks.size() != 52 || n_ssm != 24 ||
        n_attn != 4 || n_moe != 0) {
        std::printf("FAIL Nemotron-H-8B pattern: %s\n", err.c_str());
        return false;
    }

    // 2. Nemotron-3-Nano-4B (dense hybrid M, *, -)
    const std::string p_4b = "M-M-M-M*-M-M-M-M*-M-M-M-M*-M-";
    if (!parse_pattern(p_4b, blocks, n_ssm, n_attn, n_moe, err) || blocks.size() != 29 || n_moe != 0) {
        std::printf("FAIL Nemotron-3-Nano-4B pattern: %s\n", err.c_str());
        return false;
    }

    // 3. Nemotron-3-Nano-30B-A3B (52 layers: 23 M, 6 *, 23 E)
    const std::string p_30b = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
    if (!parse_pattern(p_30b, blocks, n_ssm, n_attn, n_moe, err) || blocks.size() != 52 || n_ssm != 23 ||
        n_attn != 6 || n_moe != 23) {
        std::printf("FAIL Nemotron-3-Nano-30B-A3B pattern: %s\n", err.c_str());
        return false;
    }

    // 4. Nemotron-3-Super-120B-A12B (88 layers of M, *, E)
    const std::string p_120b =
        "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEME";
    if (!parse_pattern(p_120b, blocks, n_ssm, n_attn, n_moe, err) || blocks.size() != 88 || n_attn != 12 ||
        n_moe == 0) {
        std::printf("FAIL Nemotron-3-Super-120B-A12B pattern (len=%zu): %s\n", p_120b.size(), err.c_str());
        return false;
    }

    // 5. Invalid pattern rejection
    if (parse_pattern("MEMX", blocks, n_ssm, n_attn, n_moe, err)) {
        std::printf("FAIL invalid pattern accepted\n");
        return false;
    }
    std::printf("pattern_parsing OK (8B, 4B, 30B-A3B, 120B-A12B)\n");
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    if (!test_pattern_parsing()) return 1;
    if (!test_conv_prep_and_scan()) return 1;
    if (!test_gated_group_rmsnorm_and_relu2()) return 1;
    std::printf("PASS\n");
    return 0;
}
