// native_window_moe (the shared and the routed experts of a small window in two launches) against the launches it replaces:
// shared_expert_multi, native_expert_grouped, native_moe_combine_multi.  Synthetic weights, no model.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

#include <basalt/gpu/runtime.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "GPU error in %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template<typename T> static T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc"); ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template<typename T> static T* up(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size()); ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); return p;
}
static std::vector<float> down(const float* p, size_t n) {
    std::vector<float> v(n); ck(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost), "down"); return v;
}
static int g_bad = 0;
static void cmp(const char* what, int T, const std::vector<float>& a, const std::vector<float>& b) {
    size_t diff = 0; double mx = 0, ref = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::memcmp(&a[i], &b[i], 4) != 0) ++diff;
        mx = std::max(mx, std::fabs((double) a[i] - b[i])); ref = std::max(ref, std::fabs((double) a[i]));
    }
    if (diff) ++g_bad;
    std::printf("T %d %-7s %8zu of %8zu differ, max |d| %.3g of max |v| %.3g%s\n", T, what, diff, a.size(), mx, ref, diff ? "  DIFF" : "");
}
int main(int argc, char** argv) {
    const bool bench = argc > 1 && !std::strcmp(argv[1], "bench");   // times native_window_moe on cold weights instead
    constexpr int N = 2048, F = 512, K = 8;
    const int E = bench ? 640 : 40;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, F);
    std::vector<uint8_t*> blob;
    std::vector<uint8_t> b(L.bytes);
    for (int e = 0; e < E; ++e) {
        if (bench && e > 0) { blob.push_back(up(b)); continue; }
        for (auto& x : b) x = (uint8_t) byte(rng);
        const size_t tail = L.bytes - 16;
        for (size_t o = 0; o + 36 <= tail; o += 36)
            for (int j = 0; j < 4; ++j) b[o + j] = (uint8_t) (((1 + byte(rng) % 4) << 3) | (byte(rng) & 7));
        const float t[4] = {0.02f, 0.02f, 0.5f, 0.0f};
        std::memcpy(&b[tail], t, 16);
        blob.push_back(up(b));
    }
    auto i8 = [&](int rows, int n, float s) {
        std::vector<uint8_t> w((size_t) rows * n + rows * 4);
        for (int i = 0; i < rows * n; ++i) w[i] = (uint8_t) (int8_t) (byte(rng) - 128);
        for (int r = 0; r < rows; ++r) { const float v = s * (1.0f + 0.3f * nd(rng)); std::memcpy(&w[(size_t) rows * n + 4 * r], &v, 4); }
        return up(w);
    };
    k::NativeSharedWeights sw;
    sw.gate_type = sw.up_type = sw.down_type = k::kNativeI8Row;
    sw.gate_data = i8(F, N, 0.0004f); sw.up_data = i8(F, N, 0.0004f); sw.down_data = i8(N, F, 0.001f);
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    if (bench) {   // sets of groups through all blobs in turn
        std::printf("expert %zu bytes\n", (size_t) L.bytes);
        for (int T = 1; T <= 8; ++T)
            for (const int G : {8, 16, 24, 40}) {
                if (G > T * K || (T > 1 && G < 16)) continue;
                constexpr int SETS = 16;
                const int cap = T * K;
                std::vector<unsigned long long*> dp(SETS);
                for (int i = 0; i < SETS; ++i) {
                    std::vector<unsigned long long> ptr;
                    for (int g = 0; g < G; ++g) ptr.push_back((unsigned long long) blob[(i * G + g) % E]);
                    dp[i] = up(ptr);
                }
                std::vector<int32_t> start{0}, dst, tok, ng{G};
                for (int g = 0; g < G; ++g) {
                    for (int d = g; d < cap; d += G) { dst.push_back(d); tok.push_back(d / K); }
                    start.push_back((int32_t) dst.size());
                }
                auto *ds = up(start), *dd = up(dst), *dt = up(tok), *dn = up(ng);
                std::vector<float> x((size_t) T * N, 0.5f), w(cap, 0.1f), gg(T, 0.f);
                float *dx = up(x), *dw = up(w), *dg = up(gg);
                void* xq = dalloc<uint8_t>((size_t) T * (N / 32) * 36);
                k::native_quantize_q8_1(dx, xq, N, T, s);
                void* scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap, F));
                k::WindowSharedExpert ks;
                ks.w_gate = sw.gate_data; ks.w_up = sw.up_data; ks.w_down = sw.down_data;
                ks.gate = dalloc<float>((size_t) T * F); ks.up = dalloc<float>((size_t) T * F); ks.g = dg;
                ks.hq = dalloc<uint8_t>((size_t) T * (F / 32) * 36); ks.out = dalloc<float>((size_t) T * N);
                ks.weights = dw; ks.sum = dalloc<float>((size_t) T * N);
                float* parts = dalloc<float>((size_t) cap * N);
                ks.n_tok = T; ks.n_embd = N; ks.n_ff = F; ks.k = K;
                std::vector<double> v;
                for (int r = 0; r < 6; ++r) {
                    cudaStreamSynchronize(s);
                    const auto a = std::chrono::steady_clock::now();
                    for (int i = 0; i < 240; ++i) k::native_window_moe(L, ks, dp[i % SETS], ds, dn, dd, dt, cap, cap, xq, scr, parts, s);
                    cudaStreamSynchronize(s);
                    if (r) v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 240);
                }
                std::sort(v.begin(), v.end());
                const double mb = (double) G * L.bytes + 3.0 * N * F;
                std::printf("T %d groups %2d  %6.2f us  %5.1f MB  %4.0f GB/s\n", T, G, v[2], mb / 1e6, mb / v[2] / 1e3);
            }
        return 0;
    }
    for (int T = 1; T <= 8; ++T)
        for (int rep = 0; rep < 3; ++rep) {
            const int cap = T * K;
            std::vector<float> x((size_t) T * N), w(cap), g(T);
            for (auto& v : x) v = nd(rng);
            for (auto& v : w) v = std::fabs(nd(rng)) * 0.2f;
            for (auto& v : g) v = nd(rng);
            // each token picks K distinct experts, later repetitions from fewer of them (groups of many entries)
            const int pool = rep == 0 ? E : rep == 1 ? 14 : K;
            std::vector<std::vector<int>> by(E);
            for (int t = 0; t < T; ++t) {
                std::vector<int> p(pool); for (int i = 0; i < pool; ++i) p[i] = i;
                std::shuffle(p.begin(), p.end(), rng);
                for (int i = 0; i < K; ++i) by[p[i]].push_back(t * K + i);
            }
            std::vector<unsigned long long> ptr; std::vector<int32_t> start{0}, dst, tok;
            for (int e = 0; e < E; ++e) if (!by[e].empty()) {
                ptr.push_back((unsigned long long) blob[e]);
                for (int d : by[e]) { dst.push_back(d); tok.push_back(d / K); }
                start.push_back((int32_t) dst.size());
            }
            std::vector<int32_t> ng{(int32_t) ptr.size()};
            auto *dp = up(ptr); auto *ds = up(start), *dd = up(dst), *dt = up(tok), *dn = up(ng);
            float *dx = up(x), *dw = up(w), *dg = up(g);
            void* xq = dalloc<uint8_t>((size_t) T * (N / 32) * 36);
            k::native_quantize_q8_1(dx, xq, N, T, s);
            void* scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap, F));
            float *gate = dalloc<float>((size_t) T * F), *u = dalloc<float>((size_t) T * F);
            float *sh[2], *parts[2], *sum[2];
            for (int i = 0; i < 2; ++i) { sh[i] = dalloc<float>((size_t) T * N); parts[i] = dalloc<float>((size_t) cap * N); sum[i] = dalloc<float>((size_t) T * N); }
            sw.q8_1 = xq; sw.x_q8_ready = true;
            k::shared_expert_multi(T, dx, sw, nullptr, gate, u, dg, sh[0], N, F, s);
            const auto g0 = (ck(cudaStreamSynchronize(s), "sync"), down(gate, (size_t) T * F));
            // the reference takes every entry as a group of its own: the rounding of one entry, whatever the group's size
            std::vector<unsigned long long> ptr1; std::vector<int32_t> start1{0};
            for (int g = 0; g < ng[0]; ++g)
                for (int e = start[g]; e < start[g + 1]; ++e) { ptr1.push_back(ptr[g]); start1.push_back(e + 1); }
            auto *dp1 = up(ptr1); auto *ds1 = up(start1), *dn1 = up(std::vector<int32_t>{(int32_t) ptr1.size()});
            k::native_expert_grouped(L, dp1, ds1, dn1, dd, dt, cap, cap, xq, scr, parts[0], s);
            k::native_moe_combine_multi(parts[0], dw, sh[0], sum[0], N, K, T, s);
            k::WindowSharedExpert ks;
            ks.w_gate = sw.gate_data; ks.w_up = sw.up_data; ks.w_down = sw.down_data; ks.gate = gate; ks.up = u; ks.g = dg;
            ks.hq = dalloc<uint8_t>((size_t) T * (F / 32) * 36); ks.out = sh[1]; ks.weights = dw; ks.sum = sum[1];
            ks.n_tok = T; ks.n_embd = N; ks.n_ff = F; ks.k = K;
            if (!k::native_window_moe_ok(L, ks, cap)) { std::printf("native_window_moe_ok: no\n"); return 1; }
            for (int i = 0; i < 3; ++i)
                k::native_window_moe(L, ks, dp, ds, dn, dd, dt, cap, cap, xq, scr, parts[1], s);
            ck(cudaStreamSynchronize(s), "sync");
            std::printf("groups %d  ", ng[0]);
            cmp("gate", T, g0, down(gate, (size_t) T * F));
            cmp("shared", T, down(sh[0], (size_t) T * N), down(sh[1], (size_t) T * N));
            cmp("parts", T, down(parts[0], (size_t) cap * N), down(parts[1], (size_t) cap * N));
            cmp("sum", T, down(sum[0], (size_t) T * N), down(sum[1], (size_t) T * N));
            if (T > 1) {
                // Decode the same anchor alone. Comparing only equal widths misses window-dependent rounding.
                k::shared_expert_multi(1, dx, sw, nullptr, gate, u, dg, sh[0], N, F, s);
                ck(cudaStreamSynchronize(s), "anchor");
                cmp("anchor", T, down(sh[0], N), down(sh[1], N));
            }
            for (void* p : {(void*) dp, (void*) ds, (void*) dd, (void*) dt, (void*) dn, (void*) dx, (void*) dw, (void*) dg, xq, scr, (void*) gate, (void*) u, ks.hq,
                            (void*) sh[0], (void*) sh[1], (void*) parts[0], (void*) parts[1], (void*) sum[0], (void*) sum[1]}) cudaFree(p);
        }
    std::printf(g_bad ? "%d comparisons differ\n" : "PASS\n", g_bad);
    return g_bad ? 1 : 0;
}
