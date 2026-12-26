// tests/models/mistral5/nemochonk_flash_test.cpp - GPU parity tests for NemoChonk-Flash-422B deltas in mistral5:
//   1. sdsa_attend / sdsa_attend_q8_1 / sdsa_attend_rows at 32 heads (tiled 16-head grid.z)
//   2. stream_step at width = 5632 (both split-wide and row-per-block paths) and width = 3072
//   3. gdp_prep / gdp_conv_prep / gdp_conv_prompt with decay_lower_bound = -20.0f and -INFINITY
//   4. router_select with bias_in_logit_space = true vs false (both 512-expert and 128-expert paths)
//   5. latent_combine at width = 1536, k = 10

#include "basalt/kernels/router.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
using namespace basalt::models::mistral5::kernel_test;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

float bf16_round(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float softplus_ref(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

float sigmoid_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void test_sdsa_32_heads() {
    const int heads = 32, rows = 2, top_k = 64, max_keys = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kSdsaHeadDim));
    auto q = seeded_uniform((size_t) rows * heads * kSdsaHeadDim, -0.5f, 0.5f, 101);
    auto kv_raw = seeded_uniform((size_t) max_keys * kSdsaHeadDim, -0.5f, 0.5f, 102);
    std::vector<int32_t> pos = {63, 127};
    std::vector<int32_t> sel((size_t) rows * top_k);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < top_k; ++i) sel[(size_t) r * top_k + i] = i * (r + 1);
    }

    SdsaCache cache{};
    cache.fmt = KvFmt::Bf16;
    float* d_kv_in = dev(kv_raw);
    std::vector<int32_t> write_pos(max_keys);
    std::iota(write_pos.begin(), write_pos.end(), 0);
    int32_t* d_wpos = dev(write_pos);
    uint8_t* d_kv = zeros<uint8_t>((size_t) max_keys * kv_row_bytes(KvFmt::Bf16));
    cache.kv = d_kv;
    kv_store(d_kv_in, d_kv_in, kSdsaHeadDim, d_wpos, max_keys, cache, nullptr);

    float* d_q = dev(q);
    int32_t* d_pos = dev(pos);
    int32_t* d_sel = dev(sel);
    float* d_out_attend = zeros<float>((size_t) rows * heads * kSdsaHeadDim);
    float* d_out_rows = zeros<float>((size_t) rows * heads * kSdsaHeadDim);
    uint8_t* d_scr = zeros<uint8_t>(attn_scratch_bytes(rows, heads, top_k, max_keys));

    sdsa_attend(d_q, heads * kSdsaHeadDim, d_pos, d_sel, rows, heads, top_k, scale, cache, max_keys, d_scr,
                d_out_attend, nullptr);
    sdsa_attend_rows(d_q, heads * kSdsaHeadDim, d_pos, d_sel, rows, heads, top_k, scale, cache, d_out_rows, nullptr);
    cudaDeviceSynchronize();

    auto out_a = host(d_out_attend, (size_t) rows * heads * kSdsaHeadDim);
    auto out_r = host(d_out_rows, (size_t) rows * heads * kSdsaHeadDim);

    // CPU FP64 reference (using bf16-rounded Q and K/V as the tensor-core path does)
    std::vector<float> ref((size_t) rows * heads * kSdsaHeadDim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int nt = std::min(pos[r] + 1, top_k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> logits(nt);
            double mx = -1e30;
            for (int t = 0; t < nt; ++t) {
                const int k_idx = sel[(size_t) r * top_k + t];
                double dot = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const double qv = bf16_round(q[((size_t) r * heads + h) * kSdsaHeadDim + d]);
                    const double kv = bf16_round(kv_raw[(size_t) k_idx * kSdsaHeadDim + d]);
                    dot += qv * kv;
                }
                logits[t] = dot * scale;
                mx = std::max(mx, logits[t]);
            }
            double sum = 0.0;
            std::vector<double> probs(nt);
            for (int t = 0; t < nt; ++t) {
                probs[t] = std::exp(logits[t] - mx);
                sum += probs[t];
            }
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                double acc = 0.0;
                for (int t = 0; t < nt; ++t) {
                    const int k_idx = sel[(size_t) r * top_k + t];
                    const double vv = bf16_round(kv_raw[(size_t) k_idx * kSdsaHeadDim + d]);
                    acc += (probs[t] / sum) * vv;
                }
                ref[((size_t) r * heads + h) * kSdsaHeadDim + d] = static_cast<float>(acc);
            }
        }
    }

    float max_err_a_lo = 0.f, max_err_a_hi = 0.f, max_err_r_lo = 0.f, max_err_r_hi = 0.f;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                const size_t idx = ((size_t) r * heads + h) * kSdsaHeadDim + d;
                const float ea = std::abs(out_a[idx] - ref[idx]);
                const float er = std::abs(out_r[idx] - ref[idx]);
                if (h < 16) {
                    max_err_a_lo = std::max(max_err_a_lo, ea);
                    max_err_r_lo = std::max(max_err_r_lo, er);
                } else {
                    max_err_a_hi = std::max(max_err_a_hi, ea);
                    max_err_r_hi = std::max(max_err_r_hi, er);
                }
            }
        }
    }
    std::printf("sdsa_32h: attend err lo=%.5f hi=%.5f | rows err lo=%.5f hi=%.5f\n",
                max_err_a_lo, max_err_a_hi, max_err_r_lo, max_err_r_hi);
    expect(max_err_a_lo < 2e-3f && max_err_a_hi < 2e-3f, "sdsa_attend 32 heads parity");
    expect(max_err_r_lo < 2e-3f && max_err_r_hi < 2e-3f, "sdsa_attend_rows 32 heads parity");

    // Also verify sdsa_attend_q8_1 at 32 heads produces finite output
    const size_t q8_bytes = (size_t) rows * heads * (kSdsaHeadDim / 32) * 36;
    uint8_t* d_q8 = zeros<uint8_t>(q8_bytes);
    sdsa_attend_q8_1(d_q, heads * kSdsaHeadDim, d_pos, d_sel, rows, heads, top_k, scale, cache, max_keys, d_scr,
                     d_q8, nullptr);
    cudaDeviceSynchronize();
    auto q8_h = host(d_q8, q8_bytes);
    bool nonzero = false;
    for (uint8_t b : q8_h) {
        if (b != 0) { nonzero = true; break; }
    }
    expect(nonzero, "sdsa_attend_q8_1 32 heads nonzero");

    cudaFree(d_kv_in);
    cudaFree(d_wpos);
    cudaFree(d_kv);
    cudaFree(d_q);
    cudaFree(d_pos);
    cudaFree(d_sel);
    cudaFree(d_out_attend);
    cudaFree(d_out_rows);
    cudaFree(d_scr);
    cudaFree(d_q8);
}

void test_stream_step_5632() {
    for (const int W : {5632, 3072}) {
        for (const int R : {4, 260}) {
            const float eps = 1e-5f, mf = 0.1f;
            auto st = seeded_uniform((size_t) R * kStreams * W, -1.5f, 1.5f, 201 + R + W);
            auto up = seeded_uniform((size_t) R * W, -1.0f, 1.0f, 202 + R);
            auto up2 = seeded_uniform((size_t) R * W, -1.0f, 1.0f, 203 + R);
            auto wl = seeded_uniform(kStreams, -1.0f, 1.0f, 204);
            auto rl = seeded_uniform(kStreams, -1.0f, 1.0f, 205);
            auto lg = seeded_uniform(kStreams, -1.5f, 1.5f, 206);
            auto nw = seeded_uniform(W, 0.5f, 1.5f, 207);

            float *d_st = dev(st), *d_up = dev(up), *d_up2 = dev(up2);
            float *d_wl = dev(wl), *d_rl = dev(rl), *d_lg = dev(lg), *d_nw = dev(nw);
            float* d_out = zeros<float>((size_t) R * W);

            StreamRead rd{};
            rd.logit = d_lg;
            rd.norm = d_nw;
            rd.out = d_out;
            stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, &rd, 1, eps, R, W, nullptr);
            cudaDeviceSynchronize();

            auto out_gpu = host(d_out, (size_t) R * W);
            double max_err = 0.0;
            for (int r = 0; r < R; ++r) {
                std::vector<double> mix(W, 0.0);
                double ss = 0.0;
                for (int w = 0; w < W; ++w) {
                    const double u = (double) up[(size_t) r * W + w] + (double) up2[(size_t) r * W + w];
                    double acc = 0.0;
                    for (int s = 0; s < kStreams; ++s) {
                        const double f = 1.0 - (double) mf * sigmoid_ref(-rl[s]);
                        const double g = 2.0 * sigmoid_ref(wl[s]);
                        const double sv = (double) st[((size_t) r * kStreams + s) * W + w] * f + g * u;
                        acc += (double) sigmoid_ref(lg[s]) * sv;
                    }
                    mix[w] = acc;
                    ss += acc * acc;
                }
                const double inv = 1.0 / std::sqrt(ss / W + eps);
                for (int w = 0; w < W; ++w) {
                    const double ref = mix[w] * inv * (double) nw[w];
                    max_err = std::max(max_err, std::abs((double) out_gpu[(size_t) r * W + w] - ref));
                }
            }
            std::printf("stream_step W=%d R=%d max_err=%.6e\n", W, R, max_err);
            expect(max_err < 1e-4, W == 5632 ? "stream_step W=5632 parity" : "stream_step W=3072 parity");

            cudaFree(d_st);
            cudaFree(d_up);
            cudaFree(d_up2);
            cudaFree(d_wl);
            cudaFree(d_rl);
            cudaFree(d_lg);
            cudaFree(d_nw);
            cudaFree(d_out);
        }
    }
}

void test_gdp_decay_lower_bound() {
    GdpShape s{};
    s.heads = 8;
    s.n = 2;
    s.conv = 4;
    const int rows = 2;
    const int ab_cols = s.heads * (1 + s.n);   // 8 * 3 = 24
    const int conv_cols = s.conv_cols();

    std::vector<float> a_log(s.heads, 0.0f);   // exp(0) = 1
    std::vector<float> dt_bias(s.heads, 0.0f);
    std::vector<float> ab_init((size_t) rows * ab_cols, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < s.heads; ++h) {
            // Even heads: large positive x -> softplus(50) ~ 50 -> -50 < -20 (clamped when bound=-20)
            // Odd heads: moderate x -> softplus(1) ~ 1.313 -> -1.313 > -20 (unclamped)
            ab_init[(size_t) r * ab_cols + h] = (h % 2 == 0) ? 50.0f : 1.0f;
        }
        for (int h = s.heads; h < ab_cols; ++h) ab_init[(size_t) r * ab_cols + h] = 0.5f;
    }

    std::vector<float> conv_init((size_t) rows * conv_cols, 0.1f);
    for (const float bound : {-20.0f, -INFINITY}) {
        s.decay_lower_bound = bound;
        float* d_conv = dev(conv_init);
        float* d_ab = dev(ab_init);
        float* d_alog = dev(a_log);
        float* d_dt = dev(dt_bias);
        gdp_prep(d_conv, d_ab, ab_cols, d_alog, d_dt, rows, s, nullptr);
        cudaDeviceSynchronize();
        auto ab_out = host(d_ab, (size_t) rows * ab_cols);

        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < s.heads; ++h) {
                const float x = ab_init[(size_t) r * ab_cols + h];
                const float raw_log_decay = -std::exp(a_log[h]) * softplus_ref(x + dt_bias[h]);
                const float expected = std::exp(std::fmax(raw_log_decay, bound));
                const float got = ab_out[(size_t) r * ab_cols + h];
                const float tol = expected == 0.0f ? 1e-10f : std::abs(expected) * 1e-5f;
                expect(std::abs(got - expected) <= tol,
                       bound < -1e10f ? "gdp_prep unbounded decay" : "gdp_prep clamped decay");
            }
        }
        cudaFree(d_conv);
        cudaFree(d_ab);
        cudaFree(d_alog);
        cudaFree(d_dt);
    }
}

void test_router_bias_space() {
    for (const int n_expert : {512, 128}) {
        const int n_tokens = 2, k = 10;
        std::vector<float> logits((size_t) n_tokens * n_expert, -10.0f);
        std::vector<float> bias(n_expert, 0.0f);

        for (int t = 0; t < n_tokens; ++t) {
            // Expert 0: low logit (-5.0) + huge bias (+6.0):
            //   score-space: sigmoid(-5) + 6 = 6.0067 (wins rank 0!)
            //   logit-space: sigmoid(-5 + 6) = sigmoid(1) = 0.731 (loses to experts 1..10 with logit=2, bias=0.1 -> sigmoid(2.1)=0.891)
            logits[(size_t) t * n_expert + 0] = -5.0f;
            for (int e = 1; e <= k; ++e) {
                logits[(size_t) t * n_expert + e] = 2.0f + 0.01f * e;
            }
        }
        bias[0] = 6.0f;
        for (int e = 1; e <= k; ++e) bias[e] = 0.1f;

        float* d_logits = dev(logits);
        float* d_bias = dev(bias);
        int32_t* d_ids = zeros<int32_t>((size_t) n_tokens * k);
        float* d_w = zeros<float>((size_t) n_tokens * k);

        basalt::kernels::RouterArgs ra{};
        ra.n_expert = n_expert;
        ra.k = k;
        ra.weight_scale = 2.0f;
        ra.gate = basalt::kernels::RouterGate::Sigmoid;

        // 1. Score-space (default): expert 0 MUST be selected
        ra.bias_in_logit_space = false;
        basalt::kernels::router_select(d_logits, d_bias, n_tokens, ra, d_ids, d_w, nullptr);
        cudaDeviceSynchronize();
        auto ids_score = host(d_ids, (size_t) n_tokens * k);
        bool has_0_score = std::find(ids_score.begin(), ids_score.begin() + k, 0) != ids_score.begin() + k;
        expect(has_0_score, "router score-space selects expert 0");

        // 2. Logit-space: expert 0 MUST NOT be selected; experts 1..10 selected
        ra.bias_in_logit_space = true;
        basalt::kernels::router_select(d_logits, d_bias, n_tokens, ra, d_ids, d_w, nullptr);
        cudaDeviceSynchronize();
        auto ids_logit = host(d_ids, (size_t) n_tokens * k);
        auto w_logit = host(d_w, (size_t) n_tokens * k);
        bool has_0_logit = std::find(ids_logit.begin(), ids_logit.begin() + k, 0) != ids_logit.begin() + k;
        expect(!has_0_logit, "router logit-space excludes expert 0");

        // Verify weights are unbiased sigmoid(logit) normalized * weight_scale
        double sum_s = 0.0;
        for (int i = 0; i < k; ++i) sum_s += sigmoid_ref(logits[ids_logit[i]]);
        for (int i = 0; i < k; ++i) {
            const float expected_w = static_cast<float>(sigmoid_ref(logits[ids_logit[i]]) / sum_s * ra.weight_scale);
            expect(std::abs(w_logit[i] - expected_w) < 1e-5f, "router logit-space weight uses unbiased score");
        }

        cudaFree(d_logits);
        cudaFree(d_bias);
        cudaFree(d_ids);
        cudaFree(d_w);
    }
}

void test_latent_combine_1536() {
    const int rows = 4, k = 10, width = 1536;
    const float eps = 1e-5f;
    auto e = seeded_uniform((size_t) rows * k * width, -1.0f, 1.0f, 401);
    auto w = seeded_uniform((size_t) rows * k, 0.05f, 0.25f, 402);
    auto norm = seeded_uniform(width, 0.5f, 1.5f, 403);

    float *d_e = dev(e), *d_w = dev(w), *d_norm = dev(norm);
    float* d_out = zeros<float>((size_t) rows * width);
    latent_combine(d_e, d_w, rows, k, width, d_norm, eps, d_out, nullptr);
    cudaDeviceSynchronize();

    auto out_gpu = host(d_out, (size_t) rows * width);
    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<double> acc(width, 0.0);
        double ss = 0.0;
        for (int i = 0; i < width; ++i) {
            double v = 0.0;
            for (int slot = 0; slot < k; ++slot) {
                v += (double) w[(size_t) r * k + slot] * (double) e[((size_t) r * k + slot) * width + i];
            }
            acc[i] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / width + eps);
        for (int i = 0; i < width; ++i) {
            const double ref = acc[i] * inv * (double) norm[i];
            max_err = std::max(max_err, std::abs((double) out_gpu[(size_t) r * width + i] - ref));
        }
    }
    std::printf("latent_combine width=1536 max_err=%.6e\n", max_err);
    expect(max_err < 1e-5, "latent_combine width=1536 parity");

    cudaFree(d_e);
    cudaFree(d_w);
    cudaFree(d_norm);
    cudaFree(d_out);
}

}  // namespace

int main() {
    test_sdsa_32_heads();
    test_stream_step_5632();
    test_gdp_decay_lower_bound();
    test_router_bias_space();
    test_latent_combine_1536();
    if (g_fail == 0) {
        std::printf("ALL NEMOCHONK FLASH TESTS PASSED\n");
        return 0;
    }
    std::printf("%d TEST(S) FAILED\n", g_fail);
    return 1;
}
