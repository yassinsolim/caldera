// tests/diffusion/diffusion_kernels_test.cu - CPU-vs-GPU parity & scheduler/PNG verification.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "basalt/diffusion/kernels.hpp"
#include "basalt/diffusion/png.hpp"
#include "basalt/diffusion/scheduler.hpp"
#include "basalt/gpu/runtime.hpp"

using namespace basalt::diffusion;

namespace {

#define CHECK_GPU(call)                                                                          \
    do {                                                                                         \
        cudaError_t err_ = (call);                                                               \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "GPU error %s at %s:%d\n",                                      \
                         cudaGetErrorString(err_), __FILE__, __LINE__);                          \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

int g_failures = 0;

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CHECK_GPU(cudaMalloc(&d, h.size() * sizeof(T)));
    CHECK_GPU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
T* alloc_dev(size_t n) {
    T* d = nullptr;
    CHECK_GPU(cudaMalloc(&d, n * sizeof(T)));
    CHECK_GPU(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}

template <typename T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK_GPU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> rand_normal(std::mt19937& rng, size_t n, float stddev = 1.0f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - ref[i]));
    }
    return m;
}

void check_err(const char* name, double max_err, double gate) {
    const bool ok = (max_err <= gate) && std::isfinite(max_err);
    std::printf("  %-36s max_err = %.3e (gate %.1e) %s\n",
                name, max_err, gate, ok ? "PASS" : "FAIL");
    if (!ok) ++g_failures;
}

void test_adaln_zero(std::mt19937& rng) {
    constexpr int N = 37;
    constexpr int C = 384;
    constexpr float eps = 1e-6f;

    auto h_x = rand_normal(rng, N * C);
    auto h_gamma = rand_normal(rng, C);
    auto h_beta = rand_normal(rng, C, 0.2f);
    auto h_scale = rand_normal(rng, N * C, 0.5f);
    auto h_shift = rand_normal(rng, N * C, 0.5f);
    auto h_gate = rand_normal(rng, C, 0.5f);

    float* d_x = upload(h_x);
    float* d_gamma = upload(h_gamma);
    float* d_beta = upload(h_beta);
    float* d_scale = upload(h_scale);
    float* d_shift = upload(h_shift);
    float* d_gate = upload(h_gate);
    float* d_y = alloc_dev<float>(N * C);

    for (bool use_rms : {false, true}) {
        const int cond_stride = use_rms ? 0 : C;
        launch_adaln_zero(d_x, d_gamma, d_beta, d_scale, d_shift, d_y,
                          N, C, cond_stride, eps, use_rms, 0);
        CHECK_GPU(cudaDeviceSynchronize());
        auto got = download(d_y, N * C);

        std::vector<double> ref(N * C);
        for (int t = 0; t < N; ++t) {
            double mean = 0.0;
            if (!use_rms) {
                for (int c = 0; c < C; ++c) mean += h_x[t * C + c];
                mean /= C;
            }
            double var = 0.0;
            for (int c = 0; c < C; ++c) {
                double d = h_x[t * C + c] - mean;
                var += d * d;
            }
            var /= C;
            double inv = 1.0 / std::sqrt(var + eps);
            int coff = t * cond_stride;
            for (int c = 0; c < C; ++c) {
                double norm_v = (h_x[t * C + c] - mean) * inv * h_gamma[c] + h_beta[c];
                ref[t * C + c] = (1.0 + h_scale[coff + c]) * norm_v + h_shift[coff + c];
            }
        }
        check_err(use_rms ? "adaln_zero (RMSNorm, broadcast)" : "adaln_zero (LayerNorm, per-tok)",
                  max_abs_diff(got, ref), 1e-4);
    }

    // Residual gate
    auto h_res = rand_normal(rng, N * C);
    auto h_upd = rand_normal(rng, N * C);
    float* d_res = upload(h_res);
    float* d_upd = upload(h_upd);
    launch_residual_gate(d_res, d_upd, d_gate, N, C, 0, 0);
    CHECK_GPU(cudaDeviceSynchronize());
    auto got_res = download(d_res, N * C);
    std::vector<double> ref_res(N * C);
    for (int t = 0; t < N; ++t) {
        for (int c = 0; c < C; ++c) {
            ref_res[t * C + c] = static_cast<double>(h_res[t * C + c]) +
                                 static_cast<double>(h_gate[c]) * h_upd[t * C + c];
        }
    }
    check_err("residual_gate", max_abs_diff(got_res, ref_res), 1e-4);

    CHECK_GPU(cudaFree(d_x));
    CHECK_GPU(cudaFree(d_gamma));
    CHECK_GPU(cudaFree(d_beta));
    CHECK_GPU(cudaFree(d_scale));
    CHECK_GPU(cudaFree(d_shift));
    CHECK_GPU(cudaFree(d_gate));
    CHECK_GPU(cudaFree(d_y));
    CHECK_GPU(cudaFree(d_res));
    CHECK_GPU(cudaFree(d_upd));
}

void test_rope(std::mt19937& rng) {
    // 2D RoPE
    {
        constexpr int H_p = 8, W_p = 12, N = H_p * W_p;
        constexpr int n_heads = 8, head_dim = 128;
        constexpr float theta = 10000.0f;

        auto h_qk = rand_normal(rng, N * n_heads * head_dim);
        float* d_qk = upload(h_qk);
        launch_rope_2d(d_qk, N, n_heads, head_dim, W_p, theta, 0);
        CHECK_GPU(cudaDeviceSynchronize());
        auto got = download(d_qk, h_qk.size());

        std::vector<double> ref(h_qk.size());
        const int half_dim = head_dim / 2;
        const int axis_pairs = half_dim / 2;
        const int axis_dim = head_dim / 2;
        for (int t = 0; t < N; ++t) {
            const double py = static_cast<double>(t / W_p);
            const double px = static_cast<double>(t % W_p);
            for (int h = 0; h < n_heads; ++h) {
                for (int p = 0; p < half_dim; ++p) {
                    const bool is_x = (p >= axis_pairs);
                    const int pair_in_axis = is_x ? (p - axis_pairs) : p;
                    const double pos = is_x ? px : py;
                    const double freq = std::pow(static_cast<double>(theta),
                                                 -2.0 * pair_in_axis / axis_dim);
                    const double angle = pos * freq;
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    const size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim + 2 * p;
                    const double v0 = h_qk[base];
                    const double v1 = h_qk[base + 1];
                    ref[base]     = v0 * c - v1 * s;
                    ref[base + 1] = v0 * s + v1 * c;
                }
            }
        }
        check_err("rope_2d (8x12, D=128)", max_abs_diff(got, ref), 1e-4);
        CHECK_GPU(cudaFree(d_qk));
    }

    // 3D RoPE (t, y, x)
    {
        constexpr int N = 64, n_heads = 4, head_dim = 128;
        constexpr int d_t = 32, d_y = 48, d_x = 48;
        constexpr float theta = 256.0f;

        auto h_qk = rand_normal(rng, N * n_heads * head_dim);
        std::vector<float> h_pos(N * 3);
        for (int t = 0; t < N; ++t) {
            if (t < 16) {
                h_pos[t * 3 + 0] = static_cast<float>(t);
                h_pos[t * 3 + 1] = 0.0f;
                h_pos[t * 3 + 2] = 0.0f;
            } else {
                const int img_i = t - 16;
                h_pos[t * 3 + 0] = 0.0f;
                h_pos[t * 3 + 1] = static_cast<float>(img_i / 8);
                h_pos[t * 3 + 2] = static_cast<float>(img_i % 8);
            }
        }

        float* d_qk = upload(h_qk);
        float* d_pos = upload(h_pos);
        launch_rope_3d(d_qk, d_pos, N, n_heads, head_dim, d_t, d_y, d_x, theta, 0);
        CHECK_GPU(cudaDeviceSynchronize());
        auto got = download(d_qk, h_qk.size());

        std::vector<double> ref(h_qk.size());
        const int half_dim = head_dim / 2;
        const int p_t = d_t / 2, p_y = d_y / 2;
        for (int t = 0; t < N; ++t) {
            for (int h = 0; h < n_heads; ++h) {
                for (int p = 0; p < half_dim; ++p) {
                    double pos = 0.0;
                    int pair_in_axis = 0;
                    int axis_dim = 0;
                    if (p < p_t) {
                        pos = h_pos[t * 3 + 0];
                        pair_in_axis = p;
                        axis_dim = d_t;
                    } else if (p < p_t + p_y) {
                        pos = h_pos[t * 3 + 1];
                        pair_in_axis = p - p_t;
                        axis_dim = d_y;
                    } else {
                        pos = h_pos[t * 3 + 2];
                        pair_in_axis = p - p_t - p_y;
                        axis_dim = d_x;
                    }
                    const double freq = std::pow(static_cast<double>(theta),
                                                 -2.0 * pair_in_axis / axis_dim);
                    const double angle = pos * freq;
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    const size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim + 2 * p;
                    const double v0 = h_qk[base];
                    const double v1 = h_qk[base + 1];
                    ref[base]     = v0 * c - v1 * s;
                    ref[base + 1] = v0 * s + v1 * c;
                }
            }
        }
        check_err("rope_3d (32/48/48, D=128)", max_abs_diff(got, ref), 1e-4);
        CHECK_GPU(cudaFree(d_qk));
        CHECK_GPU(cudaFree(d_pos));
    }
}

void test_bidir_attn_case(std::mt19937& rng, int n, int n_heads, int head_dim, const char* label) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t total = static_cast<size_t>(n) * n_heads * head_dim;
    auto h_q = rand_normal(rng, total, 0.5f);
    auto h_k = rand_normal(rng, total, 0.5f);
    auto h_v = rand_normal(rng, total, 0.5f);

    float* d_q = upload(h_q);
    float* d_k = upload(h_k);
    float* d_v = upload(h_v);
    float* d_o = alloc_dev<float>(total);

    launch_bidir_attn(d_q, d_k, d_v, d_o, n, n_heads, head_dim, scale, 0);
    CHECK_GPU(cudaDeviceSynchronize());
    auto got = download(d_o, total);

    std::vector<double> ref(total, 0.0);
    std::vector<double> scores(n);
    for (int h = 0; h < n_heads; ++h) {
        for (int qi = 0; qi < n; ++qi) {
            double max_s = -1e300;
            for (int ki = 0; ki < n; ++ki) {
                double dot = 0.0;
                const size_t q_off = (static_cast<size_t>(qi) * n_heads + h) * head_dim;
                const size_t k_off = (static_cast<size_t>(ki) * n_heads + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(h_q[q_off + d]) * h_k[k_off + d];
                }
                scores[ki] = dot * scale;
                max_s = std::max(max_s, scores[ki]);
            }
            double sum_exp = 0.0;
            for (int ki = 0; ki < n; ++ki) {
                scores[ki] = std::exp(scores[ki] - max_s);
                sum_exp += scores[ki];
            }
            const size_t o_off = (static_cast<size_t>(qi) * n_heads + h) * head_dim;
            for (int ki = 0; ki < n; ++ki) {
                const double w = scores[ki] / sum_exp;
                const size_t v_off = (static_cast<size_t>(ki) * n_heads + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    ref[o_off + d] += w * h_v[v_off + d];
                }
            }
        }
    }
    check_err(label, max_abs_diff(got, ref), 1e-4);

    CHECK_GPU(cudaFree(d_q));
    CHECK_GPU(cudaFree(d_k));
    CHECK_GPU(cudaFree(d_v));
    CHECK_GPU(cudaFree(d_o));
}

void test_vae_blocks(std::mt19937& rng) {
    // GroupNorm + SiLU
    {
        constexpr int B = 2, C = 32, H = 8, W = 8, G = 8;
        constexpr float eps = 1e-6f;
        const size_t total = static_cast<size_t>(B) * C * H * W;
        auto h_x = rand_normal(rng, total);
        auto h_gamma = rand_normal(rng, C);
        auto h_beta = rand_normal(rng, C, 0.2f);

        float* d_x = upload(h_x);
        float* d_gamma = upload(h_gamma);
        float* d_beta = upload(h_beta);
        float* d_y = alloc_dev<float>(total);

        for (bool silu : {false, true}) {
            launch_groupnorm_silu(d_x, d_gamma, d_beta, d_y, B, C, H, W, G, eps, silu, 0);
            CHECK_GPU(cudaDeviceSynchronize());
            auto got = download(d_y, total);

            std::vector<double> ref(total);
            const int c_per_g = C / G;
            const int spatial = H * W;
            const int g_elems = c_per_g * spatial;
            for (int b = 0; b < B; ++b) {
                for (int g = 0; g < G; ++g) {
                    const int c0 = g * c_per_g;
                    const size_t base = (static_cast<size_t>(b) * C + c0) * spatial;
                    double mean = 0.0;
                    for (int i = 0; i < g_elems; ++i) mean += h_x[base + i];
                    mean /= g_elems;
                    double var = 0.0;
                    for (int i = 0; i < g_elems; ++i) {
                        double d = h_x[base + i] - mean;
                        var += d * d;
                    }
                    var /= g_elems;
                    double inv = 1.0 / std::sqrt(var + eps);
                    for (int i = 0; i < g_elems; ++i) {
                        int c = c0 + i / spatial;
                        double v = (h_x[base + i] - mean) * inv * h_gamma[c] + h_beta[c];
                        if (silu) v = v / (1.0 + std::exp(-v));
                        ref[base + i] = v;
                    }
                }
            }
            check_err(silu ? "groupnorm_silu (silu=true)" : "groupnorm_silu (silu=false)",
                      max_abs_diff(got, ref), 1e-4);
        }
        CHECK_GPU(cudaFree(d_x));
        CHECK_GPU(cudaFree(d_gamma));
        CHECK_GPU(cudaFree(d_beta));
        CHECK_GPU(cudaFree(d_y));
    }

    // Upsample2D nearest
    {
        constexpr int B = 2, C = 16, H = 8, W = 10, SH = 2, SW = 2;
        const size_t in_n = static_cast<size_t>(B) * C * H * W;
        const size_t out_n = in_n * SH * SW;
        auto h_x = rand_normal(rng, in_n);
        float* d_x = upload(h_x);
        float* d_y = alloc_dev<float>(out_n);

        launch_upsample2d_nearest(d_x, d_y, B, C, H, W, SH, SW, 0);
        CHECK_GPU(cudaDeviceSynchronize());
        auto got = download(d_y, out_n);

        std::vector<double> ref(out_n);
        const int HO = H * SH, WO = W * SW;
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < C; ++c) {
                for (int oh = 0; oh < HO; ++oh) {
                    for (int ow = 0; ow < WO; ++ow) {
                        ref[((static_cast<size_t>(b) * C + c) * HO + oh) * WO + ow] =
                            h_x[((static_cast<size_t>(b) * C + c) * H + (oh / SH)) * W + (ow / SW)];
                    }
                }
            }
        }
        check_err("upsample2d_nearest (2x2)", max_abs_diff(got, ref), 1e-6);
        CHECK_GPU(cudaFree(d_x));
        CHECK_GPU(cudaFree(d_y));
    }

    // im2col_2d
    {
        constexpr int B = 2, C = 4, H = 8, W = 9;
        constexpr int KH = 3, KW = 3, PH = 1, PW = 1, SH = 1, SW = 1, DH = 1, DW = 1;
        const int HO = (H + 2 * PH - DH * (KH - 1) - 1) / SH + 1;
        const int WO = (W + 2 * PW - DW * (KW - 1) - 1) / SW + 1;
        const size_t in_n = static_cast<size_t>(B) * C * H * W;
        const size_t col_rows = static_cast<size_t>(C) * KH * KW;
        const size_t col_cols = static_cast<size_t>(B) * HO * WO;

        auto h_x = rand_normal(rng, in_n);
        float* d_x = upload(h_x);
        float* d_col = alloc_dev<float>(col_rows * col_cols);

        launch_im2col_2d(d_x, d_col, B, C, H, W, KH, KW, PH, PW, SH, SW, DH, DW, 0);
        CHECK_GPU(cudaDeviceSynchronize());
        auto got = download(d_col, col_rows * col_cols);

        std::vector<double> ref(col_rows * col_cols, 0.0);
        for (int c = 0; c < C; ++c) {
            for (int rk = 0; rk < KH; ++rk) {
                for (int sk = 0; sk < KW; ++sk) {
                    const size_t row = (static_cast<size_t>(c) * KH + rk) * KW + sk;
                    for (int b = 0; b < B; ++b) {
                        for (int oh = 0; oh < HO; ++oh) {
                            for (int ow = 0; ow < WO; ++ow) {
                                const size_t col = (static_cast<size_t>(b) * HO + oh) * WO + ow;
                                const int ih = oh * SH - PH + rk * DH;
                                const int iw = ow * SW - PW + sk * DW;
                                double v = 0.0;
                                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                    v = h_x[((static_cast<size_t>(b) * C + c) * H + ih) * W + iw];
                                }
                                ref[row * col_cols + col] = v;
                            }
                        }
                    }
                }
            }
        }
        check_err("im2col_2d (3x3 pad=1)", max_abs_diff(got, ref), 1e-6);
        CHECK_GPU(cudaFree(d_x));
        CHECK_GPU(cudaFree(d_col));
    }
}

void test_scheduler_and_noise() {
    FlowMatchConfig cfg;
    cfg.shift = 3.0f;
    FlowMatchEulerScheduler sched(cfg);
    sched.set_timesteps(8);

    bool mono = (sched.sigmas().size() == 9) && (sched.sigmas()[0] == 1.0f) && (sched.sigmas()[8] == 0.0f);
    for (int i = 0; i < 8; ++i) {
        if (sched.sigmas()[i] <= sched.sigmas()[i + 1]) mono = false;
    }
    check_err("scheduler monotonic sigmas", mono ? 0.0 : 1.0, 1e-6);

    // Exact Euler ODE trajectory on linear velocity v = x_noise - x_data
    constexpr size_t N = 256;
    std::vector<float> x_noise(N), x_data(N), v(N), sample(N), next_sample(N);
    generate_latent_noise(42ULL, N, x_noise.data());
    generate_latent_noise(99ULL, N, x_data.data());
    sample = x_noise;
    for (size_t i = 0; i < N; ++i) v[i] = x_noise[i] - x_data[i];

    for (int step = 0; step < sched.num_steps(); ++step) {
        sched.step(v.data(), step, sample.data(), next_sample.data(), N);
        sample.swap(next_sample);
    }
    std::vector<double> ref_data(x_data.begin(), x_data.end());
    check_err("scheduler Euler ODE trajectory", max_abs_diff(sample, ref_data), 1e-5);

    // Dynamic shift monotonicity
    FlowMatchConfig dyn_cfg;
    dyn_cfg.use_dynamic_shifting = true;
    FlowMatchEulerScheduler dyn(dyn_cfg);
    dyn.set_timesteps(4, 256);
    const float s_small = dyn.active_shift();
    dyn.set_timesteps(4, 4096);
    const float s_large = dyn.active_shift();
    check_err("scheduler dynamic shift", (s_large > s_small) ? 0.0 : 1.0, 1e-6);

    // Philox determinism + N(0, 1) moments
    constexpr size_t M = 16384;
    std::vector<float> n1(M), n2(M);
    generate_latent_noise(12345ULL, M, n1.data());
    generate_latent_noise(12345ULL, M, n2.data());
    bool eq = (n1 == n2);
    double sum = 0.0, sq = 0.0;
    for (float x : n1) {
        sum += x;
        sq += static_cast<double>(x) * x;
    }
    double mean = sum / M;
    double var = sq / M - mean * mean;
    check_err("philox noise deterministic", eq ? 0.0 : 1.0, 1e-6);
    check_err("philox noise mean ~0", std::abs(mean), 0.05);
    check_err("philox noise var ~1", std::abs(var - 1.0), 0.05);
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

void test_png_encoder() {
    constexpr int W = 32, H = 24;
    std::vector<uint8_t> rgb(W * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = (static_cast<size_t>(y) * W + x) * 3;
            rgb[idx + 0] = static_cast<uint8_t>((x * 7) & 0xFF);
            rgb[idx + 1] = static_cast<uint8_t>((y * 11) & 0xFF);
            rgb[idx + 2] = static_cast<uint8_t>(((x + y) * 5) & 0xFF);
        }
    }

    const auto png = encode_png_rgb(rgb.data(), W, H);
    static constexpr uint8_t kSig[8] = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
    bool ok = (png.size() > 8) && (std::memcmp(png.data(), kSig, 8) == 0);

    size_t pos = 8;
    int chunk_count = 0;
    bool saw_ihdr = false, saw_idat = false, saw_iend = false;
    std::vector<uint8_t> idat_payload;

    while (ok && pos + 12 <= png.size()) {
        const uint32_t len = read_be32(png.data() + pos);
        if (pos + 12 + len > png.size()) {
            ok = false;
            break;
        }
        const char* tag = reinterpret_cast<const char*>(png.data() + pos + 4);
        const uint8_t* payload = png.data() + pos + 8;
        const uint32_t got_crc = read_be32(png.data() + pos + 8 + len);
        const uint32_t calc_crc = detail::crc32_update(0u, png.data() + pos + 4, 4 + len);
        if (got_crc != calc_crc) {
            ok = false;
            break;
        }
        if (std::memcmp(tag, "IHDR", 4) == 0) {
            saw_ihdr = (len == 13) && (read_be32(payload) == W) && (read_be32(payload + 4) == H);
        } else if (std::memcmp(tag, "IDAT", 4) == 0) {
            saw_idat = true;
            idat_payload.insert(idat_payload.end(), payload, payload + len);
        } else if (std::memcmp(tag, "IEND", 4) == 0) {
            saw_iend = (len == 0);
        }
        pos += 12 + len;
        ++chunk_count;
    }

    // Verify zlib header, uncompressed stored block, Adler-32, and pixel round-trip
    bool zlib_ok = (pos == png.size()) && saw_ihdr && saw_idat && saw_iend && (chunk_count == 3);
    if (zlib_ok && idat_payload.size() >= 11) {
        const uint16_t hdr = (static_cast<uint16_t>(idat_payload[0]) << 8) | idat_payload[1];
        zlib_ok = (idat_payload[0] == 0x78u) && ((hdr % 31u) == 0u);
        const size_t raw_size = static_cast<size_t>(H) * (1 + W * 3);
        const uint16_t blk_len = static_cast<uint16_t>(idat_payload[3]) |
                                 (static_cast<uint16_t>(idat_payload[4]) << 8);
        const uint16_t blk_nlen = static_cast<uint16_t>(idat_payload[5]) |
                                  (static_cast<uint16_t>(idat_payload[6]) << 8);
        zlib_ok = zlib_ok && (idat_payload[2] == 0x01u) && (blk_len == raw_size) &&
                  (static_cast<uint16_t>(~blk_len) == blk_nlen) &&
                  (idat_payload.size() == 2 + 5 + raw_size + 4);
        if (zlib_ok) {
            const uint8_t* raw = idat_payload.data() + 7;
            const uint32_t got_adler = read_be32(raw + raw_size);
            const uint32_t calc_adler = detail::adler32_calc(raw, raw_size);
            zlib_ok = (got_adler == calc_adler);
            for (int y = 0; y < H && zlib_ok; ++y) {
                const uint8_t* row = raw + static_cast<size_t>(y) * (1 + W * 3);
                if (row[0] != 0u || std::memcmp(row + 1, rgb.data() + static_cast<size_t>(y) * W * 3, W * 3) != 0) {
                    zlib_ok = false;
                }
            }
        }
    } else {
        zlib_ok = false;
    }

    const auto b64 = encode_png_rgb_base64(rgb.data(), W, H);
    const bool b64_ok = !b64.empty() && (b64.size() % 4 == 0);
    check_err("PNG header/CRC32/Adler32/pixels", (ok && zlib_ok && b64_ok) ? 0.0 : 1.0, 1e-6);
}

}  // namespace

int main() {
    std::printf("Running diffusion_kernels_test...\n");
    std::mt19937 rng(2026);

    test_adaln_zero(rng);
    test_rope(rng);
    test_bidir_attn_case(rng, 77, 8, 64, "bidir_attn (N=77, H=8, D=64)");
    test_bidir_attn_case(rng, 130, 6, 128, "bidir_attn (N=130, H=6, D=128)");
    test_vae_blocks(rng);
    test_scheduler_and_noise();
    test_png_encoder();

    std::printf("Summary: %d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
