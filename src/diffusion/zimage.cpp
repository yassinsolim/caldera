// src/diffusion/zimage.cpp - Z-Image-Turbo S3-DiT + VAE decoder pipeline.
#include "basalt/diffusion/zimage.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/diffusion/kernels.hpp"
#include "basalt/diffusion/png.hpp"
#include "basalt/diffusion/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::diffusion {

namespace {

struct DeviceBuf {
    float* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    explicit DeviceBuf(size_t n) { alloc(n); }
    ~DeviceBuf() { reset(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(float)) != cudaSuccess) {
            ptr = nullptr;
            return false;
        }
        count = n;
        return true;
    }
    void reset() {
        if (ptr) {
            (void) cudaFree(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
};

bool upload_vec(const std::vector<float>& h, DeviceBuf& d, cudaStream_t s) {
    if (!d.alloc(h.size())) return false;
    if (h.empty()) return true;
    return cudaMemcpyAsync(d.ptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, s) == cudaSuccess;
}

bool download_vec(const float* d, size_t n, std::vector<float>& h, cudaStream_t s) {
    h.resize(n);
    if (n == 0) return true;
    if (cudaMemcpyAsync(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}

void linear_cpu(const float* x, int rows, int in_dim,
                const std::vector<float>& w, const std::vector<float>& b,
                int out_dim, float* y) {
    const bool has_b = (b.size() == static_cast<size_t>(out_dim));
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * in_dim;
        float* yr = y + static_cast<size_t>(r) * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            const float* wr = w.data() + static_cast<size_t>(o) * in_dim;
            double acc = has_b ? static_cast<double>(b[static_cast<size_t>(o)]) : 0.0;
            for (int k = 0; k < in_dim; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            yr[o] = static_cast<float>(acc);
        }
    }
}

void rms_norm_cpu(const float* x, int rows, int cols,
                  const std::vector<float>& w, float eps, float* y) {
    const bool has_w = (w.size() == static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        float* yr = y + static_cast<size_t>(r) * cols;
        double sq = 0.0;
        for (int c = 0; c < cols; ++c) {
            sq += static_cast<double>(xr[c]) * xr[c];
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / cols) + eps);
        for (int c = 0; c < cols; ++c) {
            float v = xr[c] * inv;
            if (has_w) v *= w[static_cast<size_t>(c)];
            yr[c] = v;
        }
    }
}

void silu_inplace_cpu(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
    }
}

void sinusoidal_timestep(float t, int dim, std::vector<float>& out) {
    out.assign(static_cast<size_t>(dim), 0.0f);
    const int half = dim / 2;
    const double log_max = std::log(10000.0);
    for (int i = 0; i < half; ++i) {
        const double freq = std::exp(-log_max * static_cast<double>(i) / std::max(half, 1));
        const double arg = static_cast<double>(t) * freq;
        out[static_cast<size_t>(i)] = static_cast<float>(std::cos(arg));
        out[static_cast<size_t>(half + i)] = static_cast<float>(std::sin(arg));
    }
}

bool run_adaln_gpu(const std::vector<float>& x_h, const std::vector<float>& gamma_h,
                   const std::vector<float>& scale_h, const std::vector<float>& shift_h,
                   int n, int cols, int cond_stride, float eps, bool use_rms,
                   std::vector<float>& y_h, cudaStream_t s) {
    DeviceBuf d_x, d_g, d_sc, d_sh, d_y;
    if (!upload_vec(x_h, d_x, s) || !d_y.alloc(x_h.size())) return false;
    if (!gamma_h.empty() && !upload_vec(gamma_h, d_g, s)) return false;
    if (!scale_h.empty() && !upload_vec(scale_h, d_sc, s)) return false;
    if (!shift_h.empty() && !upload_vec(shift_h, d_sh, s)) return false;
    launch_adaln_zero(d_x.ptr, d_g.ptr, nullptr, d_sc.ptr, d_sh.ptr, d_y.ptr,
                      n, cols, cond_stride, eps, use_rms, s);
    return download_vec(d_y.ptr, x_h.size(), y_h, s);
}

bool run_residual_gate_gpu(std::vector<float>& x_h, const std::vector<float>& y_h,
                           const std::vector<float>& gate_h, int n, int cols,
                           int gate_stride, cudaStream_t s) {
    DeviceBuf d_x, d_y, d_g;
    if (!upload_vec(x_h, d_x, s) || !upload_vec(y_h, d_y, s) || !upload_vec(gate_h, d_g, s)) {
        return false;
    }
    launch_residual_gate(d_x.ptr, d_y.ptr, d_g.ptr, n, cols, gate_stride, s);
    return download_vec(d_x.ptr, x_h.size(), x_h, s);
}

bool run_dit_block(const ZImageConfig& cfg, const ZImageBlockWeights& bw,
                   std::vector<float>& x, const std::vector<float>& t_emb,
                   const std::vector<float>& pos_tyx, int n, cudaStream_t s) {
    const int D = cfg.dim;
    const int H = cfg.n_heads;
    const int KVH = cfg.n_kv_heads;
    const int HD = cfg.head_dim;
    const int Q_DIM = H * HD;
    const int KV_DIM = KVH * HD;
    const int F = cfg.ffn_dim;

    const bool has_mod = !bw.adaln_w.empty() && !t_emb.empty();
    std::vector<float> scale_msa(static_cast<size_t>(D), 0.0f);
    std::vector<float> gate_msa(static_cast<size_t>(D), 1.0f);
    std::vector<float> scale_mlp(static_cast<size_t>(D), 0.0f);
    std::vector<float> gate_mlp(static_cast<size_t>(D), 1.0f);

    if (has_mod) {
        std::vector<float> mod(static_cast<size_t>(4 * D));
        linear_cpu(t_emb.data(), 1, D, bw.adaln_w, bw.adaln_b, 4 * D, mod.data());
        for (int c = 0; c < D; ++c) {
            scale_msa[static_cast<size_t>(c)] = mod[static_cast<size_t>(c)];
            gate_msa[static_cast<size_t>(c)] = std::tanh(mod[static_cast<size_t>(D + c)]);
            scale_mlp[static_cast<size_t>(c)] = mod[static_cast<size_t>(2 * D + c)];
            gate_mlp[static_cast<size_t>(c)] = std::tanh(mod[static_cast<size_t>(3 * D + c)]);
        }
    }

    // 1. Attention norm + adaLN-Zero on GPU
    std::vector<float> x_norm;
    if (!run_adaln_gpu(x, bw.attn_norm1, scale_msa, {}, n, D, 0, cfg.norm_eps, true, x_norm, s)) {
        return false;
    }

    // 2. QKV projections
    std::vector<float> q(static_cast<size_t>(n) * Q_DIM);
    std::vector<float> k(static_cast<size_t>(n) * KV_DIM);
    std::vector<float> v(static_cast<size_t>(n) * KV_DIM);
    linear_cpu(x_norm.data(), n, D, bw.w_q, {}, Q_DIM, q.data());
    linear_cpu(x_norm.data(), n, D, bw.w_k, {}, KV_DIM, k.data());
    linear_cpu(x_norm.data(), n, D, bw.w_v, {}, KV_DIM, v.data());

    // Optional QK-norm
    if (cfg.qk_norm) {
        if (!bw.q_norm.empty()) rms_norm_cpu(q.data(), n * H, HD, bw.q_norm, cfg.norm_eps, q.data());
        if (!bw.k_norm.empty()) rms_norm_cpu(k.data(), n * KVH, HD, bw.k_norm, cfg.norm_eps, k.data());
    }

    // 3. 3D RoPE + Bidirectional Attention on GPU
    DeviceBuf d_q, d_k, d_v, d_pos, d_attn;
    if (!upload_vec(q, d_q, s) || !upload_vec(k, d_k, s) || !upload_vec(v, d_v, s) ||
        !upload_vec(pos_tyx, d_pos, s) || !d_attn.alloc(static_cast<size_t>(n) * Q_DIM)) {
        return false;
    }
    launch_rope_3d(d_q.ptr, d_pos.ptr, n, H, HD,
                   cfg.axes_dims[0], cfg.axes_dims[1], cfg.axes_dims[2], cfg.rope_theta, s);
    launch_rope_3d(d_k.ptr, d_pos.ptr, n, KVH, HD,
                   cfg.axes_dims[0], cfg.axes_dims[1], cfg.axes_dims[2], cfg.rope_theta, s);

    // Expand K/V if GQA (KVH < H) on host if needed, otherwise direct GPU bidir_attn
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    if (KVH == H) {
        launch_bidir_attn(d_q.ptr, d_k.ptr, d_v.ptr, d_attn.ptr, n, H, HD, attn_scale, s);
    } else {
        std::vector<float> k_rot, v_h;
        if (!download_vec(d_k.ptr, k.size(), k_rot, s)) return false;
        v_h = v;
        std::vector<float> k_exp(static_cast<size_t>(n) * Q_DIM);
        std::vector<float> v_exp(static_cast<size_t>(n) * Q_DIM);
        const int group = H / KVH;
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < H; ++h) {
                const int kvh = h / group;
                std::memcpy(&k_exp[(static_cast<size_t>(t) * H + h) * HD],
                            &k_rot[(static_cast<size_t>(t) * KVH + kvh) * HD],
                            static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(&v_exp[(static_cast<size_t>(t) * H + h) * HD],
                            &v_h[(static_cast<size_t>(t) * KVH + kvh) * HD],
                            static_cast<size_t>(HD) * sizeof(float));
            }
        }
        DeviceBuf d_ke, d_ve;
        if (!upload_vec(k_exp, d_ke, s) || !upload_vec(v_exp, d_ve, s)) return false;
        launch_bidir_attn(d_q.ptr, d_ke.ptr, d_ve.ptr, d_attn.ptr, n, H, HD, attn_scale, s);
    }

    std::vector<float> attn_out;
    if (!download_vec(d_attn.ptr, static_cast<size_t>(n) * Q_DIM, attn_out, s)) return false;

    std::vector<float> o_proj(static_cast<size_t>(n) * D);
    linear_cpu(attn_out.data(), n, Q_DIM, bw.w_o, {}, D, o_proj.data());
    if (!bw.attn_norm2.empty()) {
        rms_norm_cpu(o_proj.data(), n, D, bw.attn_norm2, cfg.norm_eps, o_proj.data());
    }

    // 4. Residual gate on GPU
    if (!run_residual_gate_gpu(x, o_proj, gate_msa, n, D, 0, s)) return false;

    // 5. FFN norm + adaLN-Zero on GPU
    std::vector<float> ffn_in;
    if (!run_adaln_gpu(x, bw.ffn_norm1, scale_mlp, {}, n, D, 0, cfg.norm_eps, true, ffn_in, s)) {
        return false;
    }

    // 6. SwiGLU FFN
    std::vector<float> gate_v(static_cast<size_t>(n) * F);
    std::vector<float> up_v(static_cast<size_t>(n) * F);
    linear_cpu(ffn_in.data(), n, D, bw.w_gate, {}, F, gate_v.data());
    linear_cpu(ffn_in.data(), n, D, bw.w_up, {}, F, up_v.data());
    silu_inplace_cpu(gate_v.data(), gate_v.size());
    for (size_t i = 0; i < gate_v.size(); ++i) {
        gate_v[i] *= up_v[i];
    }
    std::vector<float> ffn_out(static_cast<size_t>(n) * D);
    linear_cpu(gate_v.data(), n, F, bw.w_down, {}, D, ffn_out.data());
    if (!bw.ffn_norm2.empty()) {
        rms_norm_cpu(ffn_out.data(), n, D, bw.ffn_norm2, cfg.norm_eps, ffn_out.data());
    }

    return run_residual_gate_gpu(x, ffn_out, gate_mlp, n, D, 0, s);
}

bool conv2d_gpu(const float* d_x, int c_in, int h_in, int w_in,
                const std::vector<float>& w, const std::vector<float>& b,
                int c_out, int ksize, int pad, float* d_y, cudaStream_t s) {
    const int h_out = h_in + 2 * pad - ksize + 1;
    const int w_out = w_in + 2 * pad - ksize + 1;
    const int col_rows = c_in * ksize * ksize;
    const int col_cols = h_out * w_out;

    DeviceBuf d_col(static_cast<size_t>(col_rows) * col_cols);
    if (!d_col.ptr) return false;
    launch_im2col_2d(d_x, d_col.ptr, 1, c_in, h_in, w_in,
                     ksize, ksize, pad, pad, 1, 1, 1, 1, s);

    std::vector<float> col_h;
    if (!download_vec(d_col.ptr, static_cast<size_t>(col_rows) * col_cols, col_h, s)) return false;

    std::vector<float> y_h(static_cast<size_t>(c_out) * col_cols);
    const bool has_b = (b.size() == static_cast<size_t>(c_out));
    for (int oc = 0; oc < c_out; ++oc) {
        const float* wr = w.data() + static_cast<size_t>(oc) * col_rows;
        const double bias = has_b ? static_cast<double>(b[static_cast<size_t>(oc)]) : 0.0;
        for (int p = 0; p < col_cols; ++p) {
            double acc = bias;
            for (int k = 0; k < col_rows; ++k) {
                acc += static_cast<double>(wr[k]) * col_h[static_cast<size_t>(k) * col_cols + p];
            }
            y_h[static_cast<size_t>(oc) * col_cols + p] = static_cast<float>(acc);
        }
    }
    return cudaMemcpyAsync(d_y, y_h.data(), y_h.size() * sizeof(float), cudaMemcpyHostToDevice, s) == cudaSuccess;
}

bool run_resblock_gpu(const float* d_x, const ZImageResBlockWeights& rb,
                      int h, int w, int num_groups, float eps,
                      float* d_out, cudaStream_t s) {
    const size_t in_n = static_cast<size_t>(rb.in_channels) * h * w;
    const size_t out_n = static_cast<size_t>(rb.out_channels) * h * w;

    DeviceBuf d_n1, d_g1, d_b1, d_c1, d_n2, d_g2, d_b2, d_c2, d_skip;
    if (!d_n1.alloc(in_n) || !d_c1.alloc(out_n) || !d_n2.alloc(out_n) || !d_c2.alloc(out_n)) {
        return false;
    }
    if (!upload_vec(rb.norm1_w, d_g1, s) || !upload_vec(rb.norm1_b, d_b1, s) ||
        !upload_vec(rb.norm2_w, d_g2, s) || !upload_vec(rb.norm2_b, d_b2, s)) {
        return false;
    }

    launch_groupnorm_silu(d_x, d_g1.ptr, d_b1.ptr, d_n1.ptr, 1, rb.in_channels, h, w, num_groups, eps, true, s);
    if (!conv2d_gpu(d_n1.ptr, rb.in_channels, h, w, rb.conv1_w, rb.conv1_b, rb.out_channels, 3, 1, d_c1.ptr, s)) {
        return false;
    }
    launch_groupnorm_silu(d_c1.ptr, d_g2.ptr, d_b2.ptr, d_n2.ptr, 1, rb.out_channels, h, w, num_groups, eps, true, s);
    if (!conv2d_gpu(d_n2.ptr, rb.out_channels, h, w, rb.conv2_w, rb.conv2_b, rb.out_channels, 3, 1, d_c2.ptr, s)) {
        return false;
    }

    const float* skip_ptr = d_x;
    if (rb.in_channels != rb.out_channels) {
        if (!d_skip.alloc(out_n)) return false;
        if (!conv2d_gpu(d_x, rb.in_channels, h, w, rb.skip_w, rb.skip_b, rb.out_channels, 1, 0, d_skip.ptr, s)) {
            return false;
        }
        skip_ptr = d_skip.ptr;
    }

    if (cudaMemcpyAsync(d_out, skip_ptr, out_n * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
        return false;
    }
    std::vector<float> ones(static_cast<size_t>(rb.out_channels), 1.0f);
    // Add residual in CHW -> treat as [1, out_n] or [out_n, 1] with gate=1
    DeviceBuf d_one;
    if (!upload_vec(std::vector<float>{1.0f}, d_one, s)) return false;
    launch_residual_gate(d_out, d_c2.ptr, d_one.ptr, static_cast<int>(out_n), 1, 0, s);
    return true;
}

bool run_vae_attn_gpu(const float* d_x, const ZImageVaeAttnWeights& aw,
                      int h, int w, int num_groups, float eps,
                      float* d_out, cudaStream_t s) {
    const int C = aw.channels;
    const int hw = h * w;
    const size_t total = static_cast<size_t>(C) * hw;

    DeviceBuf d_n, d_gw, d_gb;
    if (!d_n.alloc(total) || !upload_vec(aw.norm_w, d_gw, s) || !upload_vec(aw.norm_b, d_gb, s)) {
        return false;
    }
    launch_groupnorm_silu(d_x, d_gw.ptr, d_gb.ptr, d_n.ptr, 1, C, h, w, num_groups, eps, false, s);

    std::vector<float> n_chw;
    if (!download_vec(d_n.ptr, total, n_chw, s)) return false;

    // Transpose [C, HW] -> [HW, C]
    std::vector<float> n_hwc(total);
    for (int c = 0; c < C; ++c) {
        for (int p = 0; p < hw; ++p) {
            n_hwc[static_cast<size_t>(p) * C + c] = n_chw[static_cast<size_t>(c) * hw + p];
        }
    }

    std::vector<float> q(total), k(total), v(total);
    linear_cpu(n_hwc.data(), hw, C, aw.q_w, aw.q_b, C, q.data());
    linear_cpu(n_hwc.data(), hw, C, aw.k_w, aw.k_b, C, k.data());
    linear_cpu(n_hwc.data(), hw, C, aw.v_w, aw.v_b, C, v.data());

    // Single-head bidirectional attention over HW tokens if C in {64, 128}, else split into 64-dim heads
    const int head_dim = (C % 128 == 0) ? 128 : (C % 64 == 0 ? 64 : C);
    const int n_heads = C / head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> attn_hwc(total);
    if (head_dim == 64 || head_dim == 128) {
        DeviceBuf d_q, d_k, d_v, d_o;
        if (!upload_vec(q, d_q, s) || !upload_vec(k, d_k, s) || !upload_vec(v, d_v, s) || !d_o.alloc(total)) {
            return false;
        }
        launch_bidir_attn(d_q.ptr, d_k.ptr, d_v.ptr, d_o.ptr, hw, n_heads, head_dim, scale, s);
        if (!download_vec(d_o.ptr, total, attn_hwc, s)) return false;
    } else {
        // Fallback CPU attention for arbitrary tiny test channel counts
        for (int qi = 0; qi < hw; ++qi) {
            std::vector<double> scores(static_cast<size_t>(hw));
            double max_s = -1e300;
            for (int ki = 0; ki < hw; ++ki) {
                double dot = 0.0;
                for (int c = 0; c < C; ++c) {
                    dot += static_cast<double>(q[static_cast<size_t>(qi) * C + c]) *
                           k[static_cast<size_t>(ki) * C + c];
                }
                scores[static_cast<size_t>(ki)] = dot * scale;
                max_s = std::max(max_s, scores[static_cast<size_t>(ki)]);
            }
            double sum_e = 0.0;
            for (int ki = 0; ki < hw; ++ki) {
                scores[static_cast<size_t>(ki)] = std::exp(scores[static_cast<size_t>(ki)] - max_s);
                sum_e += scores[static_cast<size_t>(ki)];
            }
            for (int c = 0; c < C; ++c) {
                double acc = 0.0;
                for (int ki = 0; ki < hw; ++ki) {
                    acc += (scores[static_cast<size_t>(ki)] / sum_e) * v[static_cast<size_t>(ki) * C + c];
                }
                attn_hwc[static_cast<size_t>(qi) * C + c] = static_cast<float>(acc);
            }
        }
    }

    std::vector<float> proj_hwc(total);
    linear_cpu(attn_hwc.data(), hw, C, aw.proj_w, aw.proj_b, C, proj_hwc.data());
    std::vector<float> proj_chw(total);
    for (int c = 0; c < C; ++c) {
        for (int p = 0; p < hw; ++p) {
            proj_chw[static_cast<size_t>(c) * hw + p] = proj_hwc[static_cast<size_t>(p) * C + c];
        }
    }

    DeviceBuf d_proj, d_one;
    if (!upload_vec(proj_chw, d_proj, s) || !upload_vec(std::vector<float>{1.0f}, d_one, s)) return false;
    if (cudaMemcpyAsync(d_out, d_x, total * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
    launch_residual_gate(d_out, d_proj.ptr, d_one.ptr, static_cast<int>(total), 1, 0, s);
    return true;
}

bool decode_tensor_f32(const core::FileRange& range, uint64_t offset, uint64_t bytes,
                       const std::string& dtype, std::vector<float>& out, std::string& err) {
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    if (!core::read_range_at(range, offset, raw.data(), bytes, err)) return false;

    if (dtype == "F32") {
        out.resize(bytes / 4);
        std::memcpy(out.data(), raw.data(), bytes);
        return true;
    }
    if (dtype == "BF16") {
        const size_t n = bytes / 2;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = (static_cast<uint32_t>(raw[2 * i]) |
                                (static_cast<uint32_t>(raw[2 * i + 1]) << 8)) << 16;
            std::memcpy(&out[i], &u, 4);
        }
        return true;
    }
    err = "zimage: unsupported tensor dtype " + dtype;
    return false;
}

}  // namespace

bool ZImageConfig::validate(std::string& err) const {
    if (in_channels <= 0 || dim <= 0 || n_layers <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        err = "zimage: positive dimensions required";
        return false;
    }
    if (n_heads % n_kv_heads != 0) {
        err = "zimage: n_heads must be divisible by n_kv_heads";
        return false;
    }
    if (n_heads * head_dim != dim) {
        err = "zimage: n_heads * head_dim must equal dim";
        return false;
    }
    if (axes_dims[0] + axes_dims[1] + axes_dims[2] != head_dim ||
        (axes_dims[0] % 2) || (axes_dims[1] % 2) || (axes_dims[2] % 2)) {
        err = "zimage: axes_dims must be even and sum to head_dim";
        return false;
    }
    if (patch_size <= 0 || ffn_dim <= 0) {
        err = "zimage: patch_size and ffn_dim must be positive";
        return false;
    }
    if (vae_latent_channels <= 0 || vae_base_channels <= 0 || vae_ch_mult.empty() || vae_num_groups <= 0) {
        err = "zimage: invalid VAE configuration";
        return false;
    }
    return true;
}

ZImageDiT::ZImageDiT(ZImageConfig cfg, ZImageDiTWeights weights)
    : cfg_(std::move(cfg)), w_(std::move(weights)) {}

void ZImageDiT::patchify(const float* latent_chw, int c, int h, int w, int patch_size, float* tokens) {
    const int hp = h / patch_size;
    const int wp = w / patch_size;
    const int pdim = c * patch_size * patch_size;
    for (int py = 0; py < hp; ++py) {
        for (int px = 0; px < wp; ++px) {
            float* dst = tokens + (static_cast<size_t>(py) * wp + px) * pdim;
            int idx = 0;
            for (int ch = 0; ch < c; ++ch) {
                for (int dy = 0; dy < patch_size; ++dy) {
                    for (int dx = 0; dx < patch_size; ++dx) {
                        const int y = py * patch_size + dy;
                        const int x = px * patch_size + dx;
                        dst[idx++] = latent_chw[(static_cast<size_t>(ch) * h + y) * w + x];
                    }
                }
            }
        }
    }
}

void ZImageDiT::unpatchify(const float* tokens, int c, int h, int w, int patch_size, float* latent_chw) {
    const int hp = h / patch_size;
    const int wp = w / patch_size;
    const int pdim = c * patch_size * patch_size;
    for (int py = 0; py < hp; ++py) {
        for (int px = 0; px < wp; ++px) {
            const float* src = tokens + (static_cast<size_t>(py) * wp + px) * pdim;
            int idx = 0;
            for (int ch = 0; ch < c; ++ch) {
                for (int dy = 0; dy < patch_size; ++dy) {
                    for (int dx = 0; dx < patch_size; ++dx) {
                        const int y = py * patch_size + dy;
                        const int x = px * patch_size + dx;
                        latent_chw[(static_cast<size_t>(ch) * h + y) * w + x] = src[idx++];
                    }
                }
            }
        }
    }
}

std::vector<float> ZImageDiT::build_rope_positions(int text_len, int h_patch, int w_patch) {
    const int n_img = h_patch * w_patch;
    const int total = text_len + n_img;
    std::vector<float> pos(static_cast<size_t>(total) * 3, 0.0f);
    for (int i = 0; i < text_len; ++i) {
        pos[static_cast<size_t>(i) * 3 + 0] = static_cast<float>(i + 1);
    }
    const float t_img = static_cast<float>(text_len + 1);
    for (int i = 0; i < n_img; ++i) {
        const size_t base = static_cast<size_t>(text_len + i) * 3;
        pos[base + 0] = t_img;
        pos[base + 1] = static_cast<float>(i / w_patch);
        pos[base + 2] = static_cast<float>(i % w_patch);
    }
    return pos;
}

bool ZImageDiT::forward_step(const float* d_latent, int h, int w, float timestep,
                             const float* d_cap_feats, int text_len,
                             float* d_velocity, cudaStream_t s) const {
    if (!d_latent || !d_velocity || h % cfg_.patch_size != 0 || w % cfg_.patch_size != 0) return false;
    const int hp = h / cfg_.patch_size;
    const int wp = w / cfg_.patch_size;
    const int n_img = hp * wp;
    const int pdim = cfg_.patch_dim();
    const int D = cfg_.dim;

    std::vector<float> h_latent;
    if (!download_vec(d_latent, static_cast<size_t>(cfg_.in_channels) * h * w, h_latent, s)) return false;

    std::vector<float> img_tokens_raw(static_cast<size_t>(n_img) * pdim);
    patchify(h_latent.data(), cfg_.in_channels, h, w, cfg_.patch_size, img_tokens_raw.data());

    std::vector<float> img_tokens(static_cast<size_t>(n_img) * D);
    linear_cpu(img_tokens_raw.data(), n_img, pdim, w_.x_emb_w, w_.x_emb_b, D, img_tokens.data());

    // Timestep embedding
    std::vector<float> t_sin;
    sinusoidal_timestep(timestep * cfg_.t_scale, cfg_.t_emb_dim, t_sin);
    std::vector<float> t_h(static_cast<size_t>(D));
    linear_cpu(t_sin.data(), 1, cfg_.t_emb_dim, w_.t_mlp_w1, w_.t_mlp_b1, D, t_h.data());
    silu_inplace_cpu(t_h.data(), t_h.size());
    std::vector<float> t_emb(static_cast<size_t>(D));
    linear_cpu(t_h.data(), 1, D, w_.t_mlp_w2, w_.t_mlp_b2, D, t_emb.data());

    // Caption embedding
    std::vector<float> cap_tokens(static_cast<size_t>(text_len) * D);
    if (text_len > 0 && d_cap_feats != nullptr) {
        std::vector<float> cap_in;
        if (!download_vec(d_cap_feats, static_cast<size_t>(text_len) * cfg_.cap_feat_dim, cap_in, s)) {
            return false;
        }
        rms_norm_cpu(cap_in.data(), text_len, cfg_.cap_feat_dim, w_.cap_norm_w, cfg_.norm_eps, cap_in.data());
        linear_cpu(cap_in.data(), text_len, cfg_.cap_feat_dim, w_.cap_emb_w, w_.cap_emb_b, D, cap_tokens.data());
    }

    // Refiners
    const auto img_pos = build_rope_positions(0, hp, wp);
    for (const auto& blk : w_.noise_refiner) {
        if (!run_dit_block(cfg_, blk, img_tokens, t_emb, img_pos, n_img, s)) return false;
    }
    if (text_len > 0) {
        const auto txt_pos = build_rope_positions(text_len, 0, 1);
        for (const auto& blk : w_.context_refiner) {
            if (!run_dit_block(cfg_, blk, cap_tokens, {}, txt_pos, text_len, s)) return false;
        }
    }

    // Single-stream S3-DiT blocks over [cap_tokens, img_tokens]
    const int total_tokens = text_len + n_img;
    std::vector<float> x(static_cast<size_t>(total_tokens) * D);
    if (text_len > 0) {
        std::memcpy(x.data(), cap_tokens.data(), cap_tokens.size() * sizeof(float));
    }
    std::memcpy(x.data() + static_cast<size_t>(text_len) * D, img_tokens.data(), img_tokens.size() * sizeof(float));

    const auto full_pos = build_rope_positions(text_len, hp, wp);
    for (const auto& blk : w_.layers) {
        if (!run_dit_block(cfg_, blk, x, t_emb, full_pos, total_tokens, s)) return false;
    }

    // Final layer on image tokens
    std::vector<float> img_out(x.begin() + static_cast<ptrdiff_t>(text_len) * D, x.end());
    std::vector<float> final_scale(static_cast<size_t>(D), 0.0f);
    if (!w_.final_adaln_w.empty()) {
        std::vector<float> t_silu = t_emb;
        silu_inplace_cpu(t_silu.data(), t_silu.size());
        linear_cpu(t_silu.data(), 1, D, w_.final_adaln_w, w_.final_adaln_b, D, final_scale.data());
    }
    std::vector<float> norm_out;
    if (!run_adaln_gpu(img_out, w_.final_norm_w, final_scale, {}, n_img, D, 0, cfg_.norm_eps, false, norm_out, s)) {
        return false;
    }

    std::vector<float> patch_out(static_cast<size_t>(n_img) * pdim);
    linear_cpu(norm_out.data(), n_img, D, w_.final_proj_w, w_.final_proj_b, pdim, patch_out.data());

    std::vector<float> vel_h(static_cast<size_t>(cfg_.in_channels) * h * w);
    unpatchify(patch_out.data(), cfg_.in_channels, h, w, cfg_.patch_size, vel_h.data());

    return cudaMemcpyAsync(d_velocity, vel_h.data(), vel_h.size() * sizeof(float),
                           cudaMemcpyHostToDevice, s) == cudaSuccess;
}

bool ZImageDiT::sample(uint64_t seed, int latent_h, int latent_w, int num_steps,
                       const float* d_cap_feats, int text_len,
                       float* d_latent, cudaStream_t s) const {
    if (!d_latent || num_steps <= 0) return false;
    const size_t n = static_cast<size_t>(cfg_.in_channels) * latent_h * latent_w;
    std::vector<float> sample_h(n);
    generate_latent_noise(seed, n, sample_h.data());
    if (cudaMemcpyAsync(d_latent, sample_h.data(), n * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }

    FlowMatchConfig fcfg;
    fcfg.shift = cfg_.scheduler_shift;
    fcfg.use_dynamic_shifting = cfg_.use_dynamic_shifting;
    FlowMatchEulerScheduler sched(fcfg);
    const int seq_len = (latent_h / cfg_.patch_size) * (latent_w / cfg_.patch_size);
    sched.set_timesteps(num_steps, seq_len);

    DeviceBuf d_vel(n);
    if (!d_vel.ptr) return false;
    std::vector<float> vel_h(n), next_h(n);

    for (int step = 0; step < num_steps; ++step) {
        const float t = sched.sigmas()[static_cast<size_t>(step)];
        if (!forward_step(d_latent, latent_h, latent_w, t, d_cap_feats, text_len, d_vel.ptr, s)) {
            return false;
        }
        if (!download_vec(d_vel.ptr, n, vel_h, s)) return false;
        sched.step(vel_h.data(), step, sample_h.data(), next_h.data(), n);
        sample_h.swap(next_h);
        if (cudaMemcpyAsync(d_latent, sample_h.data(), n * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

ZImageVAE::ZImageVAE(ZImageConfig cfg, ZImageVAEWeights weights)
    : cfg_(std::move(cfg)), w_(std::move(weights)) {}

bool ZImageVAE::decode(const float* d_latent, int latent_h, int latent_w,
                       float* d_rgb_nchw, cudaStream_t s) const {
    if (!d_latent || !d_rgb_nchw || latent_h <= 0 || latent_w <= 0) return false;
    const int lc = cfg_.vae_latent_channels;
    const size_t lat_n = static_cast<size_t>(lc) * latent_h * latent_w;

    std::vector<float> lat_h;
    if (!download_vec(d_latent, lat_n, lat_h, s)) return false;
    const float inv_scale = 1.0f / cfg_.vae_scaling_factor;
    for (float& v : lat_h) {
        v = v * inv_scale + cfg_.vae_shift_factor;
    }

    DeviceBuf d_cur;
    if (!upload_vec(lat_h, d_cur, s)) return false;

    if (!w_.post_quant_w.empty()) {
        DeviceBuf d_pq(lat_n);
        if (!d_pq.ptr || !conv2d_gpu(d_cur.ptr, lc, latent_h, latent_w,
                                      w_.post_quant_w, w_.post_quant_b, lc, 1, 0, d_pq.ptr, s)) {
            return false;
        }
        d_cur = std::move(d_pq);
    }

    int cur_c = cfg_.vae_base_channels * cfg_.vae_ch_mult.back();
    int cur_h = latent_h;
    int cur_w = latent_w;
    {
        DeviceBuf d_in(static_cast<size_t>(cur_c) * cur_h * cur_w);
        if (!d_in.ptr || !conv2d_gpu(d_cur.ptr, lc, cur_h, cur_w,
                                      w_.conv_in_w, w_.conv_in_b, cur_c, 3, 1, d_in.ptr, s)) {
            return false;
        }
        d_cur = std::move(d_in);
    }

    // Mid block
    {
        DeviceBuf d_next(static_cast<size_t>(cur_c) * cur_h * cur_w);
        if (!d_next.ptr || !run_resblock_gpu(d_cur.ptr, w_.mid_res1, cur_h, cur_w,
                                             cfg_.vae_num_groups, cfg_.vae_eps, d_next.ptr, s)) {
            return false;
        }
        d_cur = std::move(d_next);
    }
    if (w_.mid_attn.channels > 0) {
        DeviceBuf d_next(static_cast<size_t>(cur_c) * cur_h * cur_w);
        if (!d_next.ptr || !run_vae_attn_gpu(d_cur.ptr, w_.mid_attn, cur_h, cur_w,
                                             cfg_.vae_num_groups, cfg_.vae_eps, d_next.ptr, s)) {
            return false;
        }
        d_cur = std::move(d_next);
    }
    {
        DeviceBuf d_next(static_cast<size_t>(cur_c) * cur_h * cur_w);
        if (!d_next.ptr || !run_resblock_gpu(d_cur.ptr, w_.mid_res2, cur_h, cur_w,
                                             cfg_.vae_num_groups, cfg_.vae_eps, d_next.ptr, s)) {
            return false;
        }
        d_cur = std::move(d_next);
    }

    // Up blocks
    for (const auto& ub : w_.up_blocks) {
        for (const auto& rb : ub.resnets) {
            const int out_c = rb.out_channels;
            DeviceBuf d_next(static_cast<size_t>(out_c) * cur_h * cur_w);
            if (!d_next.ptr || !run_resblock_gpu(d_cur.ptr, rb, cur_h, cur_w,
                                                 cfg_.vae_num_groups, cfg_.vae_eps, d_next.ptr, s)) {
                return false;
            }
            cur_c = out_c;
            d_cur = std::move(d_next);
        }
        if (ub.has_upsample) {
            const int nh = cur_h * 2;
            const int nw = cur_w * 2;
            DeviceBuf d_up(static_cast<size_t>(cur_c) * nh * nw);
            DeviceBuf d_conv(static_cast<size_t>(cur_c) * nh * nw);
            if (!d_up.ptr || !d_conv.ptr) return false;
            launch_upsample2d_nearest(d_cur.ptr, d_up.ptr, 1, cur_c, cur_h, cur_w, 2, 2, s);
            if (!conv2d_gpu(d_up.ptr, cur_c, nh, nw, ub.upsample_conv_w, ub.upsample_conv_b,
                            cur_c, 3, 1, d_conv.ptr, s)) {
                return false;
            }
            cur_h = nh;
            cur_w = nw;
            d_cur = std::move(d_conv);
        }
    }

    // Final norm + conv_out -> 3 RGB channels
    DeviceBuf d_gn(static_cast<size_t>(cur_c) * cur_h * cur_w);
    DeviceBuf d_gw, d_gb;
    if (!d_gn.ptr || !upload_vec(w_.conv_norm_out_w, d_gw, s) || !upload_vec(w_.conv_norm_out_b, d_gb, s)) {
        return false;
    }
    launch_groupnorm_silu(d_cur.ptr, d_gw.ptr, d_gb.ptr, d_gn.ptr,
                          1, cur_c, cur_h, cur_w, cfg_.vae_num_groups, cfg_.vae_eps, true, s);
    return conv2d_gpu(d_gn.ptr, cur_c, cur_h, cur_w, w_.conv_out_w, w_.conv_out_b, 3, 3, 1, d_rgb_nchw, s);
}

bool ZImageVAE::to_rgb_u8(const float* d_rgb_nchw, int height, int width,
                          std::vector<uint8_t>& rgb_out, cudaStream_t s) {
    if (!d_rgb_nchw || height <= 0 || width <= 0) return false;
    const size_t hw = static_cast<size_t>(height) * width;
    std::vector<float> h_chw;
    if (!download_vec(d_rgb_nchw, 3 * hw, h_chw, s)) return false;

    rgb_out.resize(3 * hw);
    for (size_t i = 0; i < hw; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v = std::clamp(h_chw[static_cast<size_t>(c) * hw + i] * 0.5f + 0.5f, 0.0f, 1.0f);
            rgb_out[3 * i + static_cast<size_t>(c)] = static_cast<uint8_t>(std::lround(v * 255.0f));
        }
    }
    return true;
}

ZImagePipeline::ZImagePipeline(ZImageConfig cfg, ZImageDiTWeights dit_w, ZImageVAEWeights vae_w)
    : cfg_(std::move(cfg)),
      dit_(std::make_unique<ZImageDiT>(cfg_, std::move(dit_w))),
      vae_(std::make_unique<ZImageVAE>(cfg_, std::move(vae_w))) {}

bool ZImagePipeline::load_pack(const std::string& path, std::string& err) {
    core::ModelFile mf;
    if (!mf.open(path, err) || !mf.load_meta(err)) return false;

    const core::Json* zcfg = mf.meta().get("zimage_config");
    if (!zcfg || !zcfg->is_object()) {
        err = "zimage: pack missing zimage_config in meta";
        return false;
    }

    auto jint = [&](const char* k, int def) {
        const core::Json* v = zcfg->get(k);
        return (v && v->is_number()) ? static_cast<int>(v->i64()) : def;
    };
    auto jflt = [&](const char* k, float def) {
        const core::Json* v = zcfg->get(k);
        return (v && v->is_number()) ? static_cast<float>(v->num()) : def;
    };

    ZImageConfig cfg;
    cfg.in_channels = jint("in_channels", cfg.in_channels);
    cfg.dim = jint("dim", cfg.dim);
    cfg.n_layers = jint("n_layers", cfg.n_layers);
    cfg.n_refiner_layers = jint("n_refiner_layers", cfg.n_refiner_layers);
    cfg.n_heads = jint("n_heads", cfg.n_heads);
    cfg.n_kv_heads = jint("n_kv_heads", cfg.n_heads);
    cfg.head_dim = jint("head_dim", cfg.dim / cfg.n_heads);
    cfg.ffn_dim = jint("ffn_dim", cfg.ffn_dim);
    cfg.patch_size = jint("patch_size", cfg.patch_size);
    cfg.cap_feat_dim = jint("cap_feat_dim", cfg.cap_feat_dim);
    cfg.t_emb_dim = jint("t_emb_dim", cfg.t_emb_dim);
    cfg.t_scale = jflt("t_scale", cfg.t_scale);
    cfg.rope_theta = jflt("rope_theta", cfg.rope_theta);
    cfg.norm_eps = jflt("norm_eps", cfg.norm_eps);
    cfg.default_steps = jint("default_steps", cfg.default_steps);
    cfg.scheduler_shift = jflt("scheduler_shift", cfg.scheduler_shift);
    cfg.vae_latent_channels = jint("vae_latent_channels", cfg.vae_latent_channels);
    cfg.vae_scale_factor = jint("vae_scale_factor", cfg.vae_scale_factor);
    cfg.vae_scaling_factor = jflt("vae_scaling_factor", cfg.vae_scaling_factor);
    cfg.vae_shift_factor = jflt("vae_shift_factor", cfg.vae_shift_factor);
    cfg.vae_base_channels = jint("vae_base_channels", cfg.vae_base_channels);
    cfg.vae_num_res_blocks = jint("vae_num_res_blocks", cfg.vae_num_res_blocks);
    cfg.vae_num_groups = jint("vae_num_groups", cfg.vae_num_groups);
    cfg.vae_eps = jflt("vae_eps", cfg.vae_eps);

    if (const core::Json* axes = zcfg->get("axes_dims"); axes && axes->is_array() && axes->items.size() == 3) {
        for (size_t i = 0; i < 3; ++i) cfg.axes_dims[i] = static_cast<int>(axes->items[i].i64());
    }
    if (const core::Json* mults = zcfg->get("vae_ch_mult"); mults && mults->is_array() && !mults->items.empty()) {
        cfg.vae_ch_mult.clear();
        for (const auto& item : mults->items) cfg.vae_ch_mult.push_back(static_cast<int>(item.i64()));
    }
    if (!cfg.validate(err)) return false;

    const core::Json* tensors = mf.meta().get("tensors");
    core::FileRange wsec = mf.range("weights");
    if (wsec.empty()) wsec = mf.range("gguf");
    if (!tensors || !tensors->is_object() || wsec.empty()) {
        err = "zimage: pack missing tensors or weights section";
        return false;
    }

    auto load_opt = [&](const std::string& name, std::vector<float>& dst) -> bool {
        const core::Json* t = tensors->get(name);
        if (!t || !t->is_object()) return true;
        const core::Json* off = t->get("offset");
        const core::Json* nb = t->get("bytes");
        const core::Json* tp = t->get("type");
        if (!off || !nb || !tp) {
            err = "zimage: malformed tensor entry " + name;
            return false;
        }
        return decode_tensor_f32(wsec, off->u64(), nb->u64(), tp->s, dst, err);
    };

    ZImageDiTWeights dw;
    if (!load_opt("dit.t_mlp_w1", dw.t_mlp_w1) || !load_opt("dit.t_mlp_b1", dw.t_mlp_b1) ||
        !load_opt("dit.t_mlp_w2", dw.t_mlp_w2) || !load_opt("dit.t_mlp_b2", dw.t_mlp_b2) ||
        !load_opt("dit.x_emb_w", dw.x_emb_w) || !load_opt("dit.x_emb_b", dw.x_emb_b) ||
        !load_opt("dit.cap_norm_w", dw.cap_norm_w) || !load_opt("dit.cap_emb_w", dw.cap_emb_w) ||
        !load_opt("dit.cap_emb_b", dw.cap_emb_b) || !load_opt("dit.final_norm_w", dw.final_norm_w) ||
        !load_opt("dit.final_adaln_w", dw.final_adaln_w) || !load_opt("dit.final_adaln_b", dw.final_adaln_b) ||
        !load_opt("dit.final_proj_w", dw.final_proj_w) || !load_opt("dit.final_proj_b", dw.final_proj_b)) {
        return false;
    }

    auto load_block = [&](const std::string& pfx, ZImageBlockWeights& b) -> bool {
        return load_opt(pfx + ".attn_norm1", b.attn_norm1) && load_opt(pfx + ".attn_norm2", b.attn_norm2) &&
               load_opt(pfx + ".ffn_norm1", b.ffn_norm1) && load_opt(pfx + ".ffn_norm2", b.ffn_norm2) &&
               load_opt(pfx + ".w_q", b.w_q) && load_opt(pfx + ".w_k", b.w_k) &&
               load_opt(pfx + ".w_v", b.w_v) && load_opt(pfx + ".w_o", b.w_o) &&
               load_opt(pfx + ".q_norm", b.q_norm) && load_opt(pfx + ".k_norm", b.k_norm) &&
               load_opt(pfx + ".w_gate", b.w_gate) && load_opt(pfx + ".w_up", b.w_up) &&
               load_opt(pfx + ".w_down", b.w_down) && load_opt(pfx + ".adaln_w", b.adaln_w) &&
               load_opt(pfx + ".adaln_b", b.adaln_b);
    };

    dw.noise_refiner.resize(static_cast<size_t>(cfg.n_refiner_layers));
    for (int i = 0; i < cfg.n_refiner_layers; ++i) {
        if (!load_block("dit.noise_refiner." + std::to_string(i), dw.noise_refiner[static_cast<size_t>(i)])) return false;
    }
    dw.context_refiner.resize(static_cast<size_t>(cfg.n_refiner_layers));
    for (int i = 0; i < cfg.n_refiner_layers; ++i) {
        if (!load_block("dit.context_refiner." + std::to_string(i), dw.context_refiner[static_cast<size_t>(i)])) return false;
    }
    dw.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int i = 0; i < cfg.n_layers; ++i) {
        if (!load_block("dit.layers." + std::to_string(i), dw.layers[static_cast<size_t>(i)])) return false;
    }

    auto load_res = [&](const std::string& pfx, int in_c, int out_c, ZImageResBlockWeights& rb) -> bool {
        rb.in_channels = in_c;
        rb.out_channels = out_c;
        return load_opt(pfx + ".norm1_w", rb.norm1_w) && load_opt(pfx + ".norm1_b", rb.norm1_b) &&
               load_opt(pfx + ".conv1_w", rb.conv1_w) && load_opt(pfx + ".conv1_b", rb.conv1_b) &&
               load_opt(pfx + ".norm2_w", rb.norm2_w) && load_opt(pfx + ".norm2_b", rb.norm2_b) &&
               load_opt(pfx + ".conv2_w", rb.conv2_w) && load_opt(pfx + ".conv2_b", rb.conv2_b) &&
               load_opt(pfx + ".skip_w", rb.skip_w) && load_opt(pfx + ".skip_b", rb.skip_b);
    };

    ZImageVAEWeights vw;
    if (!load_opt("vae.post_quant_w", vw.post_quant_w) || !load_opt("vae.post_quant_b", vw.post_quant_b) ||
        !load_opt("vae.conv_in_w", vw.conv_in_w) || !load_opt("vae.conv_in_b", vw.conv_in_b) ||
        !load_opt("vae.conv_norm_out_w", vw.conv_norm_out_w) || !load_opt("vae.conv_norm_out_b", vw.conv_norm_out_b) ||
        !load_opt("vae.conv_out_w", vw.conv_out_w) || !load_opt("vae.conv_out_b", vw.conv_out_b)) {
        return false;
    }

    const int mid_c = cfg.vae_base_channels * cfg.vae_ch_mult.back();
    if (!load_res("vae.mid.res1", mid_c, mid_c, vw.mid_res1) ||
        !load_res("vae.mid.res2", mid_c, mid_c, vw.mid_res2)) {
        return false;
    }
    if (tensors->get("vae.mid.attn.q_w")) {
        vw.mid_attn.channels = mid_c;
        if (!load_opt("vae.mid.attn.norm_w", vw.mid_attn.norm_w) ||
            !load_opt("vae.mid.attn.norm_b", vw.mid_attn.norm_b) ||
            !load_opt("vae.mid.attn.q_w", vw.mid_attn.q_w) || !load_opt("vae.mid.attn.q_b", vw.mid_attn.q_b) ||
            !load_opt("vae.mid.attn.k_w", vw.mid_attn.k_w) || !load_opt("vae.mid.attn.k_b", vw.mid_attn.k_b) ||
            !load_opt("vae.mid.attn.v_w", vw.mid_attn.v_w) || !load_opt("vae.mid.attn.v_b", vw.mid_attn.v_b) ||
            !load_opt("vae.mid.attn.proj_w", vw.mid_attn.proj_w) || !load_opt("vae.mid.attn.proj_b", vw.mid_attn.proj_b)) {
            return false;
        }
    }

    const int n_up = static_cast<int>(cfg.vae_ch_mult.size());
    vw.up_blocks.resize(static_cast<size_t>(n_up));
    int prev_c = mid_c;
    for (int i = 0; i < n_up; ++i) {
        const int out_c = cfg.vae_base_channels * cfg.vae_ch_mult[static_cast<size_t>(n_up - 1 - i)];
        auto& ub = vw.up_blocks[static_cast<size_t>(i)];
        ub.resnets.resize(static_cast<size_t>(cfg.vae_num_res_blocks + 1));
        for (int r = 0; r <= cfg.vae_num_res_blocks; ++r) {
            const std::string pfx = "vae.up." + std::to_string(i) + ".res." + std::to_string(r);
            if (!load_res(pfx, prev_c, out_c, ub.resnets[static_cast<size_t>(r)])) return false;
            prev_c = out_c;
        }
        ub.has_upsample = (i + 1 < n_up);
        if (ub.has_upsample) {
            const std::string pfx = "vae.up." + std::to_string(i) + ".upsample";
            if (!load_opt(pfx + "_w", ub.upsample_conv_w) || !load_opt(pfx + "_b", ub.upsample_conv_b)) return false;
        }
    }

    cfg_ = std::move(cfg);
    dit_ = std::make_unique<ZImageDiT>(cfg_, std::move(dw));
    vae_ = std::make_unique<ZImageVAE>(cfg_, std::move(vw));
    return true;
}

bool ZImagePipeline::generate_png(uint64_t seed, int width, int height, int num_steps,
                                  const float* d_cap_feats, int text_len,
                                  std::vector<uint8_t>& png_bytes, cudaStream_t s) const {
    if (!dit_ || !vae_) return false;
    const int vae_scale = cfg_.vae_spatial_scale();
    if (width <= 0 || height <= 0 || width % vae_scale != 0 || height % vae_scale != 0) return false;
    const int lat_h = height / vae_scale;
    const int lat_w = width / vae_scale;
    const int steps = num_steps > 0 ? num_steps : cfg_.default_steps;

    DeviceBuf d_latent(static_cast<size_t>(cfg_.in_channels) * lat_h * lat_w);
    DeviceBuf d_rgb(static_cast<size_t>(3) * height * width);
    if (!d_latent.ptr || !d_rgb.ptr) return false;

    if (!dit_->sample(seed, lat_h, lat_w, steps, d_cap_feats, text_len, d_latent.ptr, s)) return false;
    if (!vae_->decode(d_latent.ptr, lat_h, lat_w, d_rgb.ptr, s)) return false;

    std::vector<uint8_t> rgb_u8;
    if (!ZImageVAE::to_rgb_u8(d_rgb.ptr, height, width, rgb_u8, s)) return false;
    png_bytes = encode_png_rgb(rgb_u8.data(), width, height);
    return !png_bytes.empty();
}

}  // namespace basalt::diffusion
