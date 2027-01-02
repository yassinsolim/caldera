// tests/models/qwen4exp/kernels/nvfp4_short_prefill_parity.cpp
// Verifies nvfp4_short_prefill_experts: 4 weight rows/wave vs 2 rows/wave (bitwise identical), and both against
// native_expert_grouped. Synthetic weights, no model required. Pass `bench` to time 2 vs 4 rows/wave by token count.
#include "basalt/kernels/iq_kernels.hpp"

#include <basalt/gpu/runtime.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace {
constexpr int N = 2048, F = 512;
constexpr float GUARD = -12345.5f;
int g_bad = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "GPU error in %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> T* up(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

struct Layer {
    int64_t rows = 0, first = 0;
    int groups = 0;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *tok = nullptr, *dst = nullptr, *n = nullptr;
    void *xq = nullptr, *scratch = nullptr;
    float* out = nullptr;
};

Layer layer(const std::vector<int>& counts, int first, int T, const std::vector<unsigned long long>& blobs, std::mt19937& rng) {
    Layer l;
    l.first = first;
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start{first};
    for (size_t g = 0; g < counts.size(); ++g) { ptr.push_back(blobs[g % blobs.size()]); start.push_back(start.back() + counts[g]); }
    l.groups = (int) counts.size();
    l.rows = start.back() - first;
    std::vector<int32_t> tok((size_t) start.back()), dst(tok.size());
    for (auto& t : tok) t = (int32_t) (rng() % (unsigned) T);
    std::iota(dst.begin(), dst.end(), 0);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * N);
    for (auto& v : x) v = nd(rng);
    float* dx = up(x);
    l.xq = dalloc<uint8_t>((size_t) T * (N / 32) * 36);
    k::quantize_q8_1_rows(dx, T, N, l.xq, nullptr);
    ck(cudaDeviceSynchronize(), "quantize");
    cudaFree(dx);
    l.ptr = up(ptr); l.start = up(start); l.tok = up(tok); l.dst = up(dst);
    l.n = up(std::vector<int32_t>{l.groups});
    l.scratch = dalloc<uint8_t>(k::native_expert_scratch_bytes(start.back(), F));
    l.out = dalloc<float>((size_t) (start.back() + 1) * N);
    return l;
}
void drop(Layer& l) {
    for (void* p : {(void*) l.ptr, (void*) l.start, (void*) l.tok, (void*) l.dst, (void*) l.n, l.xq, l.scratch, (void*) l.out}) cudaFree(p);
}
std::vector<float> run(const k::NativeExpertLayout& L, const Layer& l, int wave_rows) {
    const int64_t cap = l.first + l.rows;
    std::vector<float> v((size_t) (cap + 1) * N, GUARD);
    ck(cudaMemcpy(l.out, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "guards");
    if (wave_rows) k::nvfp4_short_prefill_experts(L, l.ptr, l.start, l.groups, l.tok, l.first, l.rows, cap, l.xq, l.scratch, l.out, nullptr, wave_rows);
    else k::native_expert_grouped(L, l.ptr, l.start, l.n, l.dst, l.tok, l.groups, cap, l.xq, l.scratch, l.out, nullptr, l.groups);
    ck(cudaDeviceSynchronize(), "run");
    ck(cudaMemcpy(v.data(), l.out, v.size() * 4, cudaMemcpyDeviceToHost), "download");
    return v;
}
void check(const char* name, const k::NativeExpertLayout& L, const Layer& l) {
    const std::vector<float> two = run(L, l, 2), four = run(L, l, 4), ref = run(L, l, 0);
    const size_t a = (size_t) l.first * N, b = (size_t) (l.first + l.rows) * N;
    size_t bits = 0, guard = 0, odd = 0, ref_bits = 0;
    double d = 0, m = 0, dd = 0, mm = 0;
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < four.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &four[i], 4);
        h = (h ^ u) * 1099511628211ull;
        if (std::memcmp(&two[i], &four[i], 4) != 0) ++bits;
        if (i < a || i >= b) { guard += four[i] != GUARD || two[i] != GUARD; continue; }
        if (!std::isfinite(four[i]) || !std::isfinite(ref[i])) { ++odd; continue; }
        ref_bits += std::memcmp(&ref[i], &four[i], 4) != 0;
        d = std::max(d, std::fabs((double) four[i] - ref[i]));
        m = std::max(m, std::fabs((double) ref[i]));
        dd += ((double) four[i] - ref[i]) * ((double) four[i] - ref[i]);
        mm += (double) ref[i] * ref[i];
    }
    const bool ok = bits == 0 && guard == 0 && odd == 0 && mm > 0 && std::sqrt(dd / mm) <= 1e-4;
    g_bad += !ok;
    std::printf("%-8s %5lld rows of %3d experts: 4 vs 2 rows a wave %zu differ; vs grouped %zu differ, max |d| %.3g of %.3g, rms %.3g; guards %zu, "
                "not finite %zu; %016llx%s\n", name, (long long) l.rows, l.groups, bits, ref_bits, d, m, std::sqrt(dd / mm), guard, odd, h, ok ? "" : "  FAIL");
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, F);
    if (!k::nvfp4_short_prefill_ok(L)) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    std::mt19937 rng(7);
    std::vector<unsigned long long> blobs;
    std::vector<uint8_t> b(L.bytes);
    const int distinct = bench ? 1024 : 40;
    for (int e = 0; e < distinct; ++e) {
        if (!bench || e == 0) {
            for (auto& x : b) x = (uint8_t) rng();
            const size_t tail = L.bytes - 16;
            for (size_t o = 0; o + 36 <= tail; o += 36)
                for (int j = 0; j < 4; ++j) b[o + j] = (uint8_t) (((1 + rng() % 4) << 3) | (rng() & 7));
            const float t[4] = {0.02f, 0.03f, 0.5f, 0.0f};
            std::memcpy(&b[tail], t, 16);
        }
        blobs.push_back((unsigned long long) (uintptr_t) up(b));
    }
    if (bench) {
        for (const int T : {32, 128, 256, 512, 1000}) {
            std::vector<Layer> ls;
            for (int i = 0; i < 4; ++i) {
                std::vector<int> c(256, 0);
                for (int r = 0; r < T * 10; ++r) ++c[rng() % 256];
                ls.push_back(layer(c, 0, T, {blobs.begin() + i * 256, blobs.begin() + (i + 1) * 256}, rng));
            }
            double us[3] = {1e30, 1e30, 1e30};
            for (int rep = 0; rep < 12; ++rep) {
                for (const int w : {0, 2, 4}) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 20; ++i) {
                        const Layer& l = ls[i % 4];
                        if (w == 0)
                            k::native_expert_grouped(L, l.ptr, l.start, l.n, l.dst, l.tok, l.groups, l.rows, l.xq, l.scratch, l.out, nullptr, l.groups);
                        else
                            k::nvfp4_short_prefill_experts(L, l.ptr, l.start, l.groups, l.tok, 0, l.rows, l.rows, l.xq, l.scratch, l.out, nullptr, w);
                    }
                    ck(cudaDeviceSynchronize(), "bench");
                    const int idx = w == 0 ? 0 : (w == 2 ? 1 : 2);
                    us[idx] = std::min(us[idx], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
                }
            }
            std::printf("T %4d: grouped %.1f us | 2-row %.1f us | 4-row %.1f us (vs grouped %+.1f%%, vs 2-row %+.1f%%)\n",
                        T, us[0], us[1], us[2], 100 * (us[2] / us[0] - 1), 100 * (us[2] / us[1] - 1));
            for (auto& l : ls) drop(l);
        }
        return 0;
    }
    {
        std::vector<int> c{1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 15, 16, 17, 31, 32, 33, 63, 64, 65, 200};
        Layer l = layer(c, 0, 200, blobs, rng);
        check("counts", L, l);
        drop(l);
    }
    for (const int T : {33, 64, 255, 1000}) {
        std::vector<int> c(256, 0);
        for (int r = 0; r < T * 10; ++r) ++c[rng() % 256];
        Layer l = layer(c, 37, T, blobs, rng);
        char name[16];
        std::snprintf(name, sizeof name, "T %d", T);
        check(name, L, l);
        drop(l);
    }
    std::printf("nvfp4_short_prefill_parity: %s\n", g_bad ? "FAILED" : "all ok");
    return g_bad != 0;
}
