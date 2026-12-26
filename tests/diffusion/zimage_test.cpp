// tests/diffusion/zimage_test.cpp - Unit and GPU pipeline tests for Z-Image-Turbo DiT + VAE.
#include "basalt/diffusion/zimage.hpp"
#include "basalt/diffusion/png.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

basalt::diffusion::ZImageConfig make_tiny_cfg() {
    basalt::diffusion::ZImageConfig c;
    c.in_channels = 4;
    c.dim = 8;
    c.n_layers = 1;
    c.n_refiner_layers = 1;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.head_dim = 4;
    c.ffn_dim = 16;
    c.patch_size = 2;
    c.cap_feat_dim = 6;
    c.t_emb_dim = 8;
    c.axes_dims = {0, 2, 2};
    c.default_steps = 8;
    c.vae_latent_channels = 4;
    c.vae_scale_factor = 2;
    c.vae_base_channels = 8;
    c.vae_ch_mult = {1, 2};
    c.vae_num_res_blocks = 1;
    c.vae_num_groups = 4;
    return c;
}

std::vector<float> fill_seq(size_t n, float scale, float offset = 0.01f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = offset + scale * static_cast<float>((i % 13) - 6);
    }
    return v;
}

basalt::diffusion::ZImageBlockWeights make_tiny_block(const basalt::diffusion::ZImageConfig& c) {
    basalt::diffusion::ZImageBlockWeights b;
    const int D = c.dim;
    const int QD = c.n_heads * c.head_dim;
    const int KVD = c.n_kv_heads * c.head_dim;
    const int F = c.ffn_dim;
    b.attn_norm1.assign(static_cast<size_t>(D), 1.0f);
    b.attn_norm2.assign(static_cast<size_t>(D), 1.0f);
    b.ffn_norm1.assign(static_cast<size_t>(D), 1.0f);
    b.ffn_norm2.assign(static_cast<size_t>(D), 1.0f);
    b.w_q = fill_seq(static_cast<size_t>(QD) * D, 0.02f);
    b.w_k = fill_seq(static_cast<size_t>(KVD) * D, 0.02f);
    b.w_v = fill_seq(static_cast<size_t>(KVD) * D, 0.02f);
    b.w_o = fill_seq(static_cast<size_t>(D) * QD, 0.02f);
    b.q_norm.assign(static_cast<size_t>(c.head_dim), 1.0f);
    b.k_norm.assign(static_cast<size_t>(c.head_dim), 1.0f);
    b.w_gate = fill_seq(static_cast<size_t>(F) * D, 0.02f);
    b.w_up = fill_seq(static_cast<size_t>(F) * D, 0.02f);
    b.w_down = fill_seq(static_cast<size_t>(D) * F, 0.02f);
    b.adaln_w = fill_seq(static_cast<size_t>(4 * D) * D, 0.01f);
    b.adaln_b.assign(static_cast<size_t>(4 * D), 0.0f);
    return b;
}

basalt::diffusion::ZImageDiTWeights make_tiny_dit(const basalt::diffusion::ZImageConfig& c) {
    basalt::diffusion::ZImageDiTWeights w;
    const int D = c.dim;
    const int pdim = c.patch_dim();
    w.t_mlp_w1 = fill_seq(static_cast<size_t>(D) * c.t_emb_dim, 0.02f);
    w.t_mlp_b1.assign(static_cast<size_t>(D), 0.0f);
    w.t_mlp_w2 = fill_seq(static_cast<size_t>(D) * D, 0.02f);
    w.t_mlp_b2.assign(static_cast<size_t>(D), 0.0f);
    w.x_emb_w = fill_seq(static_cast<size_t>(D) * pdim, 0.02f);
    w.x_emb_b.assign(static_cast<size_t>(D), 0.0f);
    w.cap_norm_w.assign(static_cast<size_t>(c.cap_feat_dim), 1.0f);
    w.cap_emb_w = fill_seq(static_cast<size_t>(D) * c.cap_feat_dim, 0.02f);
    w.cap_emb_b.assign(static_cast<size_t>(D), 0.0f);
    for (int i = 0; i < c.n_refiner_layers; ++i) {
        w.noise_refiner.push_back(make_tiny_block(c));
        w.context_refiner.push_back(make_tiny_block(c));
    }
    for (int i = 0; i < c.n_layers; ++i) {
        w.layers.push_back(make_tiny_block(c));
    }
    w.final_norm_w.assign(static_cast<size_t>(D), 1.0f);
    w.final_adaln_w = fill_seq(static_cast<size_t>(D) * D, 0.01f);
    w.final_adaln_b.assign(static_cast<size_t>(D), 0.0f);
    w.final_proj_w = fill_seq(static_cast<size_t>(pdim) * D, 0.02f);
    w.final_proj_b.assign(static_cast<size_t>(pdim), 0.0f);
    return w;
}

basalt::diffusion::ZImageResBlockWeights make_tiny_res(int in_c, int out_c) {
    basalt::diffusion::ZImageResBlockWeights rb;
    rb.in_channels = in_c;
    rb.out_channels = out_c;
    rb.norm1_w.assign(static_cast<size_t>(in_c), 1.0f);
    rb.norm1_b.assign(static_cast<size_t>(in_c), 0.0f);
    rb.conv1_w = fill_seq(static_cast<size_t>(out_c) * in_c * 9, 0.01f);
    rb.conv1_b.assign(static_cast<size_t>(out_c), 0.0f);
    rb.norm2_w.assign(static_cast<size_t>(out_c), 1.0f);
    rb.norm2_b.assign(static_cast<size_t>(out_c), 0.0f);
    rb.conv2_w = fill_seq(static_cast<size_t>(out_c) * out_c * 9, 0.01f);
    rb.conv2_b.assign(static_cast<size_t>(out_c), 0.0f);
    if (in_c != out_c) {
        rb.skip_w = fill_seq(static_cast<size_t>(out_c) * in_c, 0.01f);
        rb.skip_b.assign(static_cast<size_t>(out_c), 0.0f);
    }
    return rb;
}

basalt::diffusion::ZImageVAEWeights make_tiny_vae(const basalt::diffusion::ZImageConfig& c) {
    basalt::diffusion::ZImageVAEWeights w;
    const int mid_c = c.vae_base_channels * c.vae_ch_mult.back();
    w.conv_in_w = fill_seq(static_cast<size_t>(mid_c) * c.vae_latent_channels * 9, 0.01f);
    w.conv_in_b.assign(static_cast<size_t>(mid_c), 0.0f);
    w.mid_res1 = make_tiny_res(mid_c, mid_c);
    w.mid_attn.channels = mid_c;
    w.mid_attn.norm_w.assign(static_cast<size_t>(mid_c), 1.0f);
    w.mid_attn.norm_b.assign(static_cast<size_t>(mid_c), 0.0f);
    w.mid_attn.q_w = fill_seq(static_cast<size_t>(mid_c) * mid_c, 0.01f);
    w.mid_attn.q_b.assign(static_cast<size_t>(mid_c), 0.0f);
    w.mid_attn.k_w = fill_seq(static_cast<size_t>(mid_c) * mid_c, 0.01f);
    w.mid_attn.k_b.assign(static_cast<size_t>(mid_c), 0.0f);
    w.mid_attn.v_w = fill_seq(static_cast<size_t>(mid_c) * mid_c, 0.01f);
    w.mid_attn.v_b.assign(static_cast<size_t>(mid_c), 0.0f);
    w.mid_attn.proj_w = fill_seq(static_cast<size_t>(mid_c) * mid_c, 0.01f);
    w.mid_attn.proj_b.assign(static_cast<size_t>(mid_c), 0.0f);
    w.mid_res2 = make_tiny_res(mid_c, mid_c);

    const int n_up = static_cast<int>(c.vae_ch_mult.size());
    int prev_c = mid_c;
    for (int i = 0; i < n_up; ++i) {
        const int out_c = c.vae_base_channels * c.vae_ch_mult[static_cast<size_t>(n_up - 1 - i)];
        basalt::diffusion::ZImageVaeUpBlockWeights ub;
        for (int r = 0; r <= c.vae_num_res_blocks; ++r) {
            ub.resnets.push_back(make_tiny_res(prev_c, out_c));
            prev_c = out_c;
        }
        ub.has_upsample = (i + 1 < n_up);
        if (ub.has_upsample) {
            ub.upsample_conv_w = fill_seq(static_cast<size_t>(out_c) * out_c * 9, 0.01f);
            ub.upsample_conv_b.assign(static_cast<size_t>(out_c), 0.0f);
        }
        w.up_blocks.push_back(std::move(ub));
    }
    w.conv_norm_out_w.assign(static_cast<size_t>(prev_c), 1.0f);
    w.conv_norm_out_b.assign(static_cast<size_t>(prev_c), 0.0f);
    w.conv_out_w = fill_seq(static_cast<size_t>(3) * prev_c * 9, 0.01f);
    w.conv_out_b.assign(3, 0.0f);
    return w;
}

void test_config_and_patchify() {
    basalt::diffusion::ZImageConfig def;
    std::string err;
    check(def.validate(err), "default ZImageConfig validates");

    basalt::diffusion::ZImageConfig bad = def;
    bad.n_kv_heads = 7;
    check(!bad.validate(err), "invalid n_kv_heads rejected");

    bad = def;
    bad.axes_dims = {32, 32, 32};
    check(!bad.validate(err), "invalid axes_dims sum rejected");

    const int C = 4, H = 4, W = 6, P = 2;
    std::vector<float> src(static_cast<size_t>(C) * H * W);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.25f;
    std::vector<float> tok(src.size(), 0.0f), dst(src.size(), -1.0f);
    basalt::diffusion::ZImageDiT::patchify(src.data(), C, H, W, P, tok.data());
    basalt::diffusion::ZImageDiT::unpatchify(tok.data(), C, H, W, P, dst.data());
    check(src == dst, "patchify -> unpatchify round-trip exact");

    auto pos = basalt::diffusion::ZImageDiT::build_rope_positions(3, 2, 2);
    check(pos.size() == 7 * 3, "rope positions length");
    check(pos[0] == 1.0f && pos[3] == 2.0f && pos[6] == 3.0f, "text positions 1..T");
    check(pos[9] == 4.0f && pos[10] == 0.0f && pos[11] == 0.0f, "first img token [T+1,0,0]");
    check(pos[18] == 4.0f && pos[19] == 1.0f && pos[20] == 1.0f, "last img token [T+1,1,1]");
}

void test_gpu_dit_and_vae() {
    auto cfg = make_tiny_cfg();
    auto dit_w = make_tiny_dit(cfg);
    auto vae_w = make_tiny_vae(cfg);

    basalt::diffusion::ZImagePipeline pipe(cfg, dit_w, vae_w);

    const int text_len = 2;
    std::vector<float> cap_h = fill_seq(static_cast<size_t>(text_len) * cfg.cap_feat_dim, 0.1f);
    float* d_cap = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&d_cap), cap_h.size() * sizeof(float)) == cudaSuccess, "malloc d_cap");
    check(cudaMemcpy(d_cap, cap_h.data(), cap_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "copy d_cap");

    std::vector<uint8_t> png;
    check(pipe.generate_png(42, 8, 8, 8, d_cap, text_len, png, nullptr), "ZImagePipeline::generate_png");
    check(png.size() > 24, "PNG non-empty");
    check(png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G', "PNG signature");

    (void) cudaFree(d_cap);
}

}  // namespace

int main() {
    test_config_and_patchify();
    test_gpu_dit_and_vae();
    if (g_fail == 0) {
        std::printf("zimage_test: all checks passed\n");
        return 0;
    }
    return 1;
}
