// src/kernels/cuda/nvfp4_short_prefill.cuh - gfx11 short-prompt NVFP4 MoE experts (64..1024 tokens).
// Every expert of the layer runs in one launch per stage: each wave decodes R weight rows once and streams all of the
// expert's tokens past them, two tokens at a time. With R = 4, each activation is read half as often as with R = 2
// while preserving the exact per-row XOR reduction tree (bitwise identical).
// Included by iq_kernels.cu.
#if defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/gfx11_wmma.hpp"

namespace {
struct Nvfp4SpRowW {
    int v[4][4];
    float d[4];
};

#if defined(BASALT_HIP_GFX11)
__device__ __forceinline__ uint32_t nvfp4_sp_quad0(uint32_t v) {
    return __builtin_amdgcn_update_dpp(0u, v, 0x00, 0xf, 0xf, true);
}
__device__ __forceinline__ int nvfp4_sp_uniform(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}
#endif

template <int STEP>
__device__ __forceinline__ void nvfp4_sp_load(const uint8_t* row, int t, Nvfp4SpRowW& w) {
#if defined(BASALT_HIP_GFX11)
    using v2u32_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    const int iqs = t & 3;
    const block_nvfp4* base = (const block_nvfp4*) row + (t >> 2);
    v2u32_a4 q[4];
    uint32_t d[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __builtin_nontemporal_load(reinterpret_cast<const v2u32_a4*>(base[STEP * i].qs + 8 * iqs));
        d[i] = iqs == 0 ? __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(base[STEP * i].d)) : 0u;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int2 v0 = get_int_from_table_16((int) q[i][0], kvalues_fp4);
        const int2 v1 = get_int_from_table_16((int) q[i][1], kvalues_fp4);
        w.v[i][0] = v0.x; w.v[i][2] = v0.y; w.v[i][1] = v1.x; w.v[i][3] = v1.y;
        w.d[i] = nvfp4_scale_dev((nvfp4_sp_quad0(d[i]) >> (8 * iqs)) & 0xFFu);
    }
#else
    (void) row; (void) t; (void) w;
#endif
}

// s[c * R + r] = the lane's partial dot of activation x[c] with weight row w[r].
template <int STEP, int R, int N>
__device__ __forceinline__ void nvfp4_sp_dot(const Nvfp4SpRowW (&w)[R], const uint8_t* const (&x)[N], int t,
                                             float (&s)[N * R]) {
#if defined(BASALT_HIP_GFX11)
    using v4u32_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const uint32_t o0 = (uint32_t) ((t >> 2) * 2 + ((t & 3) >> 1)) * 36u, half = 4u + 16u * (t & 1);
#pragma unroll
    for (int c = 0; c < N; ++c) {
        v4u32_a4 u[4];
        float f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t o = o0 + (uint32_t) (STEP * i * 2 * 36);
            u[i] = *reinterpret_cast<const v4u32_a4*>(x[c] + (o + half));
            f[i] = __low2float(*reinterpret_cast<const half2*>(x[c] + o));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float n = (float) DP4A(w[r].v[i][3], (int) u[i][3], DP4A(w[r].v[i][2], (int) u[i][2],
                                        DP4A(w[r].v[i][1], (int) u[i][1], DP4A(w[r].v[i][0], (int) u[i][0], 0))));
                a = i == 0 ? (f[i] * w[r].d[i]) * n : fmaf(f[i] * w[r].d[i], n, a);
            }
            s[c * R + r] = a;
        }
    }
#else
    (void) w; (void) x; (void) t; (void) s;
#endif
}

// XOR-tree reduction across W lanes: lane v (of each W) receives the sum of s[v] for v < V.
template <int W, int V>
__device__ __forceinline__ float nvfp4_sp_sum(float (&s)[V], int lane) {
    static_assert((V & (V - 1)) == 0 && V <= W);
#pragma unroll
    for (int o = 1; o < W; o <<= 1) {
        const int left = V / o;
        if (left > 1) {
#pragma unroll
            for (int i = 0; i < V / 2; ++i) {
                if (2 * i >= left) break;
                const float a = s[2 * i] + __shfl_xor_sync(0xffffffffu, s[2 * i], o);
                const float b = s[2 * i + 1] + __shfl_xor_sync(0xffffffffu, s[2 * i + 1], o);
                s[i] = (lane & o) ? b : a;
            }
        } else {
            s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
        }
    }
    return s[0];
}

template <int R>
__global__ void __launch_bounds__(256) nvfp4_sp_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ ent_tok,
                                                          const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                          float* __restrict__ h) {
#if defined(BASALT_HIP_GFX11)
    const int g = blockIdx.y, lane = threadIdx.x & 31, r = ((int) blockIdx.x * 8 + (threadIdx.x >> 5)) * (R / 2);
    const int e0 = grp_start[g], e1 = grp_start[g + 1], xb = (int) (L.n_embd / 32);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    Nvfp4SpRowW w[R];   // gate r, up r, gate r + 1, up r + 1
#pragma unroll
    for (int i = 0; i < R / 2; ++i) {
        nvfp4_sp_load<8>(blob + (size_t) (r + i) * L.gu_row, lane, w[2 * i]);
        nvfp4_sp_load<8>(blob + L.up_off + (size_t) (r + i) * L.gu_row, lane, w[2 * i + 1]);
    }
    const float sg = expert_out_scale<40>(grp_ptr[g], L, 0), su = expert_out_scale<40>(grp_ptr[g], L, 1);
    const auto run = [&]<int N>(int e) {
        const uint8_t* x[N];
#pragma unroll
        for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (xq + (size_t) nvfp4_sp_uniform(ent_tok[e + c]) * xb);
        float s[N * R];
        nvfp4_sp_dot<8, R, N>(w, x, lane, s);
        const float z = nvfp4_sp_sum<32, N * R>(s, lane) * ((lane & 1) ? su : sg);
        const float up = __shfl_xor_sync(0xffffffffu, z, 1);
        if (lane < N * R && (lane & 1) == 0)
            h[(size_t) (e + lane / R) * L.n_ff + r + ((lane % R) >> 1)] = (z / (1.0f + __expf(-z))) * up;
    };
    int e = e0;
    for (; e + 1 < e1; e += 2) run.template operator()<2>(e);
    if (e < e1) run.template operator()<1>(e);
#else
    (void) grp_ptr; (void) grp_start; (void) ent_tok; (void) xq; (void) L; (void) h;
#endif
}

template <int R>
__global__ void __launch_bounds__(256) nvfp4_sp_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                            float* __restrict__ out) {
#if defined(BASALT_HIP_GFX11)
    const int g = blockIdx.y, lane = threadIdx.x & 31, t = lane & 7;
    const int r = ((int) blockIdx.x * 32 + (threadIdx.x >> 3)) * R;   // rows r .. r + R - 1
    const int e0 = grp_start[g], e1 = grp_start[g + 1], hb = (int) (L.n_ff / 32);
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    Nvfp4SpRowW w[R];
#pragma unroll
    for (int i = 0; i < R; ++i) nvfp4_sp_load<2>(wr + (size_t) i * L.d_row, t, w[i]);
    const float sc = expert_out_scale<40>(grp_ptr[g], L, 2);
    const auto run = [&]<int N>(int e) {
        const uint8_t* x[N];
#pragma unroll
        for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (hq + (size_t) (nvfp4_sp_uniform(e) + c) * hb);
        float s[N * R];
        nvfp4_sp_dot<2, R, N>(w, x, t, s);
        const float z = nvfp4_sp_sum<8, N * R>(s, t) * sc;
        if (t < N * R) out[(size_t) (e + t / R) * L.n_embd + r + t % R] = z;
    };
    int e = e0;
    for (; e + 1 < e1; e += 2) run.template operator()<2>(e);
    if (e < e1) run.template operator()<1>(e);
#else
    (void) grp_ptr; (void) grp_start; (void) hq; (void) L; (void) out;
#endif
}
}  // namespace
#endif

bool nvfp4_short_prefill_ok([[maybe_unused]] const NativeExpertLayout& L) {
#if defined(BASALT_BACKEND_HIP)
    return basalt::gpu::has_gfx11_wmma() && L.gu_type == 40 && L.up_type == 40 && L.d_type == 40 &&
           L.n_embd == 2048 && L.n_ff == 512 && L.relu2_cap <= 0.0f && !L.gelu && L.gate_softcap <= 0.0f &&
           L.up_softcap <= 0.0f && L.swiglu_limit <= 0.0f;
#else
    return false;
#endif
}

void nvfp4_short_prefill_experts([[maybe_unused]] const NativeExpertLayout& L,
                                 [[maybe_unused]] const unsigned long long* grp_ptr,
                                 [[maybe_unused]] const int32_t* grp_start, [[maybe_unused]] int n_groups,
                                 [[maybe_unused]] const int32_t* ent_tok, [[maybe_unused]] int64_t row0,
                                 [[maybe_unused]] int64_t rows, [[maybe_unused]] int64_t cap_entries,
                                 [[maybe_unused]] const void* x_q8_1, [[maybe_unused]] void* scratch,
                                 [[maybe_unused]] float* out, [[maybe_unused]] void* stream,
                                 [[maybe_unused]] int wave_rows) {
#if defined(BASALT_BACKEND_HIP)
    if (n_groups <= 0 || rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    float* h = (float*) scratch;
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + (((size_t) cap_entries * L.n_ff * 4 + 255) & ~(size_t) 255));
    const int R = wave_rows == 2 ? 2 : 4;
    const dim3 gu((unsigned) (L.n_ff / (4 * R)), (unsigned) n_groups);
    const dim3 dn((unsigned) (L.n_embd / (32 * R)), (unsigned) n_groups);
    const block_q8_1* xq = (const block_q8_1*) x_q8_1;
    if (R == 4) nvfp4_sp_gu_kernel<4><<<gu, 256, 0, s>>>(grp_ptr, grp_start, ent_tok, xq, L, h);
    else nvfp4_sp_gu_kernel<2><<<gu, 256, 0, s>>>(grp_ptr, grp_start, ent_tok, xq, L, h);
    check("nvfp4_short_prefill/gu");
    quantize_q8_1_rows(h + row0 * L.n_ff, rows, L.n_ff, hq + row0 * (L.n_ff / 32), stream);
    if (R == 4) nvfp4_sp_down_kernel<4><<<dn, 256, 0, s>>>(grp_ptr, grp_start, hq, L, out);
    else nvfp4_sp_down_kernel<2><<<dn, 256, 0, s>>>(grp_ptr, grp_start, hq, L, out);
    check("nvfp4_short_prefill/down");
#endif
}
