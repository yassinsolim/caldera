// gfx11: one expert layer of a small decode window in two launches instead of five.  HIP runs a
// stream's launches one after another, so the shared expert and the routed experts only overlap inside one launch.
//   window_moe_gu_kernel    shared gate/up rows | routed gate/up rows; the last of the 8 blocks (32 gate and 32 up rows) of
//                       a q8_1 block also writes the activation's blocks
//   window_moe_down_kernel  shared down rows (with the sigmoid gate) | routed down rows
// The arithmetic of every value is that of native_i8row_gemv_kernel, hip_i8row_swiglu_down_scale_kernel,
// native_gu_multi_kernel, swiglu_q8_1_entries_kernel and native_down_sub8_kernel.
// Included by iq_kernels.cu.
#if defined(BASALT_BACKEND_HIP)
namespace {
constexpr int kWmMaxGroups = 96, kWmMaxFf32 = 16;
__device__ unsigned g_wm_cnt[(kWmMaxGroups + 1) * kWmMaxFf32];   // the last row: the shared expert's
__device__ unsigned g_wm_dcnt[64];                               // a down block (32 columns) of every group and the shared expert

struct WmShared {
    const int8_t *w_gate, *w_up, *w_down;
    const float *s_gate, *s_up, *s_down;
    float *gate, *up;
    const float* g;
    block_q8_1* hq;
    float* out;
    const float* weights;
    float* sum;
    int n_in, n_ff, blocks, k;
};

__device__ __forceinline__ uint4 wm_load16(const void* p) {
#if defined(BASALT_HIP_GFX11)
    using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
#if defined(BASALT_HIP_GFX11)
// the first lane of every four's value in all four
__device__ __forceinline__ uint32_t wm_quad0(uint32_t v) { return __builtin_amdgcn_update_dpp(0u, v, 0x00, 0xf, 0xf, true); }
#endif
__device__ __forceinline__ int wm_dot16(const uint4& w, const int* u) {
    return DP4A(int(w.x), u[0], DP4A(int(w.y), u[1], DP4A(int(w.z), u[2], DP4A(int(w.w), u[3], 0))));
}
__device__ __forceinline__ float wm_sum32(float a) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));   // lane 0: shfl_down's tree
    return a;
}
// Every block of a q8_1 block's rows arrives once, its stores done; true in the last one, which alone drops its caches.
__device__ __forceinline__ bool wm_last(unsigned* cnt, unsigned arrivals, int& s_last) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev == arrivals - 1u;
        if (prev == arrivals - 1u) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    const bool last = s_last != 0;
    if (last) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
    return last;
}
// another block's stores, after wm_last's acquire: read once, from global memory
__device__ __forceinline__ float wm_fresh(const float* p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) float*) (uintptr_t) p);
}
__device__ __forceinline__ float wm_out_scale(unsigned long long blob, const NativeExpertLayout& L, int m) {
    return wm_fresh(nvfp4_tail((const void*) blob, L) + m);
}
__device__ __forceinline__ void wm_swiglu_block(const float* gate, const float* up, block_q8_1* hq, long long i) {
    const float g = wm_fresh(gate + i);
    const float u = wm_fresh(up + i);
    q8_1_store(__fmul_rn(g / (1.0f + __expf(-g)), u), hq, i);
}
// the shared expert's own rounding (hip_i8row_swiglu_down_scale_kernel: x * (127 / amax) to nearest even)
__device__ __forceinline__ void wm_swiglu_block_shared(const float* gate, const float* up, block_q8_1* hq, long long i) {
    const float g = wm_fresh(gate + i);
    const float u = wm_fresh(up + i);
    const float xi = __fmul_rn(__fdividef(g, __fadd_rn(1.0f, __expf(-g))), u);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = isfinite(amax / 127.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(xi * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    hq[i / 32].qs[i % 32] = (int8_t) (d > 0.0f ? q : 0);
    if (i % 32 == 0) hq[i / 32].ds = __halves2half2(__float2half(d), __float2half(isfinite(sum) ? sum : 0.0f));
}

// nvfp4_scale_dev without its branches: the code's bits are an FP16's, times 128 (all 256 codes give the same float)
__device__ __forceinline__ float wm_fp4_scale(uint32_t x) {
    uint32_t v = x & 0x7Fu;
    v = v == 0x7Fu ? 0u : v;
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (v << 7)) * 128.0f;
}

// One NVFP4 row (STEP 8: 2048 values over the warp's 32 lanes; STEP 2: 512 values over 8 lanes) against N activations of
// q8_1 blocks at x[c].  row_dot_multi's and row_dot_sub8's arithmetic for one entry with its fused multiply-adds written
// out, so an entry's bits do not depend on N.  From three activations on, a pass's loads wait for the pass before it (a
// dependency, no code): else the activations of all four passes are live at once and fewer waves fit.
// LATE (windows from five tokens on): a pass's weights are decoded when the pass before is summed, which saves registers.
template<int STEP, int N, bool LATE>
__device__ __forceinline__ void wm_row(const uint8_t* row, const uint8_t* const (&x)[N], int t, float (&s)[N]) {
#if defined(BASALT_HIP_GFX11)
    using v2u32_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    using g_v2u32 = __attribute__((address_space(1))) v2u32_a4;   // the row's address comes out of a table: said to be global
    using g_u32 = __attribute__((address_space(1))) uint32_t;
    using v4u32_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const int iqs = t & 3, kbx0 = t >> 2;
    const uintptr_t base = (uintptr_t) ((const block_nvfp4*) row + kbx0);
    v2u32_a4 q[4];
    uint32_t d[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = __builtin_nontemporal_load((const g_v2u32*) (base + STEP * i * sizeof(block_nvfp4) + offsetof(block_nvfp4, qs) + 8 * iqs));
    if (iqs == 0)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            d[i] = __builtin_nontemporal_load((const g_u32*) (base + STEP * i * sizeof(block_nvfp4) + offsetof(block_nvfp4, d)));
    const uint32_t o0 = (uint32_t) (kbx0 * 2 + (iqs >> 1)) * 36u, half = 4u + 16u * (iqs & 1);
    float a[4][N], dep = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t q0 = q[i][0], q1 = q[i][1];
        if constexpr (LATE && N > 1)
            if (i > 0) asm("" : "+v"(q0), "+v"(q1) : "v"(dep));
        const int2 v0 = get_int_from_table_16((int) q0, kvalues_fp4), v1 = get_int_from_table_16((int) q1, kvalues_fp4);
        const float d4 = wm_fp4_scale((wm_quad0(d[i]) >> (8 * iqs)) & 0xFFu);
        uint32_t o = o0 + (uint32_t) (STEP * i * 2 * 36);
        if constexpr (N > 2)
            if (i > 0) asm("" : "+v"(o) : "v"(dep));
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const v4u32_a4 u = *reinterpret_cast<const v4u32_a4*>(x[c] + (o + half));
            const float f = __low2float(*reinterpret_cast<const half2*>(x[c] + o)) * d4;
            const float n = (float) DP4A(v1.y, (int) u[3], DP4A(v1.x, (int) u[1], DP4A(v0.y, (int) u[2], DP4A(v0.x, (int) u[0], 0))));
            dep = n;
            if constexpr (STEP == 8) s[c] = i == 0 ? f * n : fmaf(f, n, s[c]);
            else a[i][c] = __fadd_rn(0.0f, f * n);   // rounded before the sum, as row_dot_sub8's
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        if constexpr (STEP == 8) s[c] = warp_sum(s[c]);
        else {
            s[c] = (a[0][c] + a[2][c]) + (a[1][c] + a[3][c]);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
#endif
}
__device__ __forceinline__ int wm_uniform(int v) {   // the same in every lane: into a scalar register
#if defined(BASALT_HIP_GFX11)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}
// f with the number of entries as a constant; a window of NC tokens has at most NC entries an expert
template<int NC, typename F>
__device__ __forceinline__ void wm_exact(int n, const F& f) {
    if (n == 1) f.template operator()<1>();
    else if (n == 2) { if constexpr (NC >= 2) f.template operator()<2>(); }
    else if (n == 3) { if constexpr (NC >= 3) f.template operator()<3>(); }
    else if (n == 4) { if constexpr (NC >= 4) f.template operator()<4>(); }
    else if (n == 5) { if constexpr (NC >= 5) f.template operator()<5>(); }
    else if constexpr (NC >= 6) f.template operator()<6>();
}

template<int NC>
__global__ void __launch_bounds__(256) window_moe_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* gate, float* up, block_q8_1* hq, int gx, int gy,
                                                        WmShared S) {
    __shared__ int s_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((int) blockIdx.x < S.blocks) {   // the shared expert: rows 0 .. 2 n_ff, a warp a row
        const int row = (int) blockIdx.x * 8 + warp;
        const bool is_up = row >= S.n_ff;
        const int r = is_up ? row - S.n_ff : row;
        const uint8_t* wr = reinterpret_cast<const uint8_t*>((is_up ? S.w_up : S.w_gate) + (size_t) r * S.n_in) + 16 * lane;
        const int b = lane >> 1, h = lane & 1, nb = S.n_in / 32;
        uint4 wq[4];   // n_in 2048
#pragma unroll
        for (int i = 0; i < 4; ++i) wq[i] = wm_load16(wr + (size_t) i * 512);
        const float sc = __ldg((is_up ? S.s_up : S.s_gate) + r);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const block_q8_1* xb = xq + (size_t) c * nb + i * 16 + b;
                a = fmaf(__low2float(xb->ds), float(wm_dot16(wq[i], reinterpret_cast<const int*>(xb->qs) + 4 * h)), a);
            }
            a = wm_sum32(a);
            if (lane == 0) (is_up ? S.up : S.gate)[(size_t) c * S.n_ff + r] = __fmul_rn(a, sc);
        }
        const int q = ((is_up ? (int) blockIdx.x * 8 - S.n_ff : (int) blockIdx.x * 8)) >> 5;
        if (wm_last(&g_wm_cnt[kWmMaxGroups * kWmMaxFf32 + q], 8u, s_last) && warp < NC)
            wm_swiglu_block_shared(S.gate, S.up, S.hq, (long long) warp * S.n_ff + q * 32 + lane);
        return;
    }
    const int bi = (int) blockIdx.x - S.blocks, by = bi / gx, bx = bi - by * gx;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int row = bx * GU_ROWS + warp;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const int q = (bx * GU_ROWS - (is_up ? (int) L.n_ff : 0)) >> 5;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const float sc = wm_out_scale(grp_ptr[g], L, is_up ? 1 : 0);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const auto run = [&]<int N>() {   // exactly N entries
                const uint8_t* x[N];
#pragma unroll
                for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (xq + wm_uniform(ent_tok[e + c]) * xb);
                float v[N];
                wm_row<8, N, (NC > 4)>(wr, x, lane, v);
                tail_scale<40>(v, sc);
#pragma unroll
                for (int c = 0; c < N; ++c)
                    if (lane == c) dst[(size_t) (e + c) * L.n_ff + r] = v[c];
            };
            wm_exact<NC>(n, run);
        }
        if (wm_last(&g_wm_cnt[g * kWmMaxFf32 + q], 8u, s_last))
            for (int e = e0 + warp; e < e1; e += 8) wm_swiglu_block(gate, up, hq, (long long) e * L.n_ff + q * 32 + lane);
    }
}

// native_moe_combine_multi's kernel for the 32 columns of down block bx, a warp a token
template<int NC>
__device__ __forceinline__ void wm_combine(const float* parts, const WmShared& S, int bx, int warp, int lane) {
    if (warp >= NC) return;
    const size_t col = (size_t) bx * 32 + lane;
    const float* p = parts + (size_t) warp * S.k * S.n_in + col;
    const float* w = S.weights + (size_t) warp * S.k;
    float sum = wm_fresh(p) * w[0];
    for (int e = 1; e < S.k; ++e) sum += wm_fresh(p + (size_t) e * S.n_in) * w[e];
    sum += wm_fresh(S.out + (size_t) warp * S.n_in + col);
    S.sum[(size_t) warp * S.n_in + col] = sum;
}

constexpr int kWmDownRows = 4;   // the shared expert's down rows a warp (n_ff 512: a load a lane each)
template<int NC>
__global__ void __launch_bounds__(256) window_moe_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* out, int gx, int gy, WmShared S) {
    __shared__ int s_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((int) blockIdx.x < S.blocks) {
        const int b = lane >> 1, h = lane & 1;
        const int r0 = ((int) blockIdx.x * 8 + warp) * kWmDownRows;
        uint4 wq[kWmDownRows];
#pragma unroll
        for (int i = 0; i < kWmDownRows; ++i)
            wq[i] = wm_load16(reinterpret_cast<const uint8_t*>(S.w_down + (size_t) (r0 + i) * 512) + 16 * lane);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* xb = S.hq + (size_t) c * 16 + b;
            const int* up = reinterpret_cast<const int*>(xb->qs) + 4 * h;
            const int u[4] = { up[0], up[1], up[2], up[3] };
            const float dx = __low2float(xb->ds);
            const float gt = __fdividef(1.0f, 1.0f + __expf(-S.g[c]));
#pragma unroll
            for (int i = 0; i < kWmDownRows; ++i) {
                // Round the product before reducing, including T=1. Contracting it into the first
                // lane add changes the shared expert when a draft changes the window width.
                const float a = wm_sum32(fmaf(dx, float(wm_dot16(wq[i], u)), 0.0f));
                if (lane == 0) S.out[(size_t) c * S.n_in + r0 + i] = (a * S.s_down[r0 + i]) * gt;
            }
        }
        if (S.sum != nullptr) {   // its 8 warps x 4 rows are down block blockIdx.x's 32 columns
            const unsigned arr = (unsigned) *n_groups + 1u;
            if (wm_last(&g_wm_dcnt[blockIdx.x], arr, s_last)) wm_combine<NC>(out, S, (int) blockIdx.x, warp, lane);
        }
        return;
    }
    const int bi = (int) blockIdx.x - S.blocks, by = bi / gx, bx = bi - by * gx;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int r = bx * kDownSub8Rows + (threadIdx.x >> 3), t = threadIdx.x & 7;
    const int hb = (int) (L.n_ff / 32);
    const size_t w_off = L.down_off + (size_t) r * L.d_row;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const float sc = wm_out_scale(grp_ptr[g], L, 2);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const auto run = [&]<int N>() {
                const uint8_t* x[N];
#pragma unroll
                for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (hq + (wm_uniform(e) + c) * hb);
                float v[N];
                wm_row<2, N, (NC > 4)>(wr, x, t, v);
                tail_scale<40>(v, sc);
#pragma unroll
                for (int c = 0; c < N; ++c)
                    if (t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = v[c];
            };
            wm_exact<NC>(n, run);
        }
        if (S.sum != nullptr && wm_last(&g_wm_dcnt[bx], (unsigned) ng + 1u, s_last)) wm_combine<NC>(out, S, bx, warp, lane);
    }
}

bool wm_gfx11() {   // BASALT_HIP_GFX11 is set in the device pass only
    static const bool on = [] {
        int dev = 0;
        cudaDeviceProp prop{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 11;
    }();
    return on;
}

template<int NC>
void window_moe_launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, const block_q8_1* X,
                   float* gate, float* up, block_q8_1* hq, float* out, int gy, WmShared S, cudaStream_t s) {
    const int gx = (int) (2 * L.n_ff / GU_ROWS), dx = (int) (L.n_embd / kDownSub8Rows);
    S.blocks = 2 * S.n_ff / 8;
    window_moe_gu_kernel<NC><<<dim3((unsigned) (S.blocks + gx * gy)), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L,
                                                                              gate, up, hq, gx, gy, S);
    check("window_moe/gu");
    S.blocks = S.n_in / (8 * kWmDownRows);
    window_moe_down_kernel<NC><<<dim3((unsigned) (S.blocks + dx * gy)), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                                                L, out, dx, gy, S);
    check("window_moe/down");
}
}  // namespace
#endif

bool native_window_moe_ok([[maybe_unused]] const NativeExpertLayout& L, [[maybe_unused]] const WindowSharedExpert& sh,
                   [[maybe_unused]] int64_t cap_groups) {
#if defined(BASALT_BACKEND_HIP)
    return wm_gfx11() && L.gu_type == 40 && L.up_type == 40 && L.d_type == 40 && L.n_embd == 2048 && L.n_ff == 512 && L.relu2_cap <= 0.0f &&
           !L.gelu && L.gate_softcap <= 0.0f && L.up_softcap <= 0.0f && L.swiglu_limit <= 0.0f && !g_old_kernels &&
           !g_grouped_v1 && cap_groups > 0 && cap_groups <= kWmMaxGroups && sh.n_tok >= 1 && sh.n_tok <= 8 &&
           sh.n_embd == 2048 && sh.n_ff == 512 &&
           (((uintptr_t) sh.w_gate | (uintptr_t) sh.w_up | (uintptr_t) sh.w_down) & 15u) == 0;
#else
    return false;
#endif
}

void native_window_moe([[maybe_unused]] const NativeExpertLayout& L, [[maybe_unused]] const WindowSharedExpert& sh,
                [[maybe_unused]] const unsigned long long* grp_ptr, [[maybe_unused]] const int32_t* grp_start,
                [[maybe_unused]] const int32_t* n_groups, [[maybe_unused]] const int32_t* ent_dst,
                [[maybe_unused]] const int32_t* ent_tok, [[maybe_unused]] int64_t cap_groups,
                [[maybe_unused]] int64_t cap_entries, [[maybe_unused]] const void* x_q8_1, [[maybe_unused]] void* scratch,
                [[maybe_unused]] float* out, [[maybe_unused]] void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const int gy = (int) std::min<int64_t>(cap_groups, g_dec_gy);
    WmShared S{};
    S.w_gate = (const int8_t*) sh.w_gate; S.s_gate = (const float*) (S.w_gate + (size_t) sh.n_ff * sh.n_embd);
    S.w_up = (const int8_t*) sh.w_up;     S.s_up = (const float*) (S.w_up + (size_t) sh.n_ff * sh.n_embd);
    S.w_down = (const int8_t*) sh.w_down; S.s_down = (const float*) (S.w_down + (size_t) sh.n_ff * sh.n_embd);
    S.gate = sh.gate; S.up = sh.up; S.g = sh.g; S.hq = (block_q8_1*) sh.hq; S.out = sh.out;
    S.n_in = sh.n_embd; S.n_ff = sh.n_ff; S.k = sh.k; S.weights = sh.weights; S.sum = sh.sum;
    const auto* X = (const block_q8_1*) x_q8_1;
    cudaStream_t s = (cudaStream_t) stream;
    switch (sh.n_tok) {
#define WM_CASE(N) case N: window_moe_launch<N>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, hq, out, gy, S, s); break;
        WM_CASE(1) WM_CASE(2) WM_CASE(3) WM_CASE(4) WM_CASE(5) WM_CASE(6) WM_CASE(7) WM_CASE(8)
#undef WM_CASE
        default: basalt::log::error("basalt", "native_window_moe: %d rows", sh.n_tok); std::exit(1);
    }
#endif
}
