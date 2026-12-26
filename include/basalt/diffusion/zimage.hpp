// include/basalt/diffusion/zimage.hpp - Z-Image-Turbo S3-DiT + VAE decoder pipeline.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "basalt/gpu/runtime.hpp"

namespace basalt::diffusion {

struct ZImageConfig {
    // S3-DiT architecture
    int in_channels = 16;
    int dim = 3840;
    int n_layers = 30;
    int n_refiner_layers = 2;
    int n_heads = 30;
    int n_kv_heads = 30;
    int head_dim = 128;
    int ffn_dim = 10240;
    int patch_size = 2;
    int f_patch_size = 1;
    int cap_feat_dim = 2560;
    int t_emb_dim = 256;
    float t_scale = 1000.0f;
    float rope_theta = 256.0f;
    std::array<int, 3> axes_dims = {32, 48, 48};
    float norm_eps = 1e-5f;
    bool qk_norm = true;

    // FlowMatch Euler scheduler
    int default_steps = 8;
    float scheduler_shift = 3.0f;
    bool use_dynamic_shifting = false;

    // 16-channel 4x/8x VAE decoder
    int vae_latent_channels = 16;
    int vae_scale_factor = 8;
    float vae_scaling_factor = 0.3611f;
    float vae_shift_factor = 0.1159f;
    int vae_base_channels = 128;
    std::vector<int> vae_ch_mult = {1, 2, 4, 4};
    int vae_num_res_blocks = 2;
    int vae_num_groups = 32;
    float vae_eps = 1e-6f;

    int patch_dim() const { return in_channels * patch_size * patch_size; }
    int vae_spatial_scale() const {
        if (vae_ch_mult.size() <= 1) return 1;
        return 1 << static_cast<int>(vae_ch_mult.size() - 1);
    }
    bool validate(std::string& err) const;
};

struct ZImageBlockWeights {
    std::vector<float> attn_norm1;   // [dim]
    std::vector<float> attn_norm2;   // [dim]
    std::vector<float> ffn_norm1;    // [dim]
    std::vector<float> ffn_norm2;    // [dim]
    std::vector<float> w_q;          // [n_heads * head_dim, dim]
    std::vector<float> w_k;          // [n_kv_heads * head_dim, dim]
    std::vector<float> w_v;          // [n_kv_heads * head_dim, dim]
    std::vector<float> w_o;          // [dim, n_heads * head_dim]
    std::vector<float> q_norm;       // [head_dim]
    std::vector<float> k_norm;       // [head_dim]
    std::vector<float> w_gate;       // [ffn_dim, dim]
    std::vector<float> w_up;         // [ffn_dim, dim]
    std::vector<float> w_down;       // [dim, ffn_dim]
    std::vector<float> adaln_w;      // [4 * dim, dim] (empty if unmodulated)
    std::vector<float> adaln_b;      // [4 * dim]
};

struct ZImageDiTWeights {
    std::vector<float> t_mlp_w1;     // [dim, t_emb_dim]
    std::vector<float> t_mlp_b1;     // [dim]
    std::vector<float> t_mlp_w2;     // [dim, dim]
    std::vector<float> t_mlp_b2;     // [dim]
    std::vector<float> x_emb_w;      // [dim, patch_dim]
    std::vector<float> x_emb_b;      // [dim]
    std::vector<float> cap_norm_w;   // [cap_feat_dim]
    std::vector<float> cap_emb_w;    // [dim, cap_feat_dim]
    std::vector<float> cap_emb_b;    // [dim]
    std::vector<ZImageBlockWeights> noise_refiner;
    std::vector<ZImageBlockWeights> context_refiner;
    std::vector<ZImageBlockWeights> layers;
    std::vector<float> final_norm_w; // [dim]
    std::vector<float> final_adaln_w;// [dim, dim]
    std::vector<float> final_adaln_b;// [dim]
    std::vector<float> final_proj_w; // [patch_dim, dim]
    std::vector<float> final_proj_b; // [patch_dim]
};

class ZImageDiT {
public:
    explicit ZImageDiT(ZImageConfig cfg = {}, ZImageDiTWeights weights = {});

    const ZImageConfig& config() const { return cfg_; }
    const ZImageDiTWeights& weights() const { return w_; }

    /// Patchify NCHW latent [in_channels, h, w] -> [h_patch * w_patch, patch_dim].
    static void patchify(const float* latent_chw, int c, int h, int w, int patch_size, float* tokens);

    /// Unpatchify [h_patch * w_patch, patch_dim] -> NCHW latent [c, h, w].
    static void unpatchify(const float* tokens, int c, int h, int w, int patch_size, float* latent_chw);

    /// Build 3D RoPE (t, y, x) positions [text_len + h_patch * w_patch, 3].
    static std::vector<float> build_rope_positions(int text_len, int h_patch, int w_patch);

    /// Run one DiT velocity prediction step: d_latent [in_channels, h, w] -> d_velocity [in_channels, h, w].
    bool forward_step(const float* d_latent, int h, int w, float timestep,
                      const float* d_cap_feats, int text_len,
                      float* d_velocity, cudaStream_t s) const;

    /// Run `num_steps` FlowMatch Euler sampling from Philox Gaussian noise into `d_latent` [in_channels, latent_h, latent_w].
    bool sample(uint64_t seed, int latent_h, int latent_w, int num_steps,
                const float* d_cap_feats, int text_len,
                float* d_latent, cudaStream_t s) const;

private:
    ZImageConfig cfg_;
    ZImageDiTWeights w_;
};

struct ZImageResBlockWeights {
    int in_channels = 0;
    int out_channels = 0;
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> conv1_w, conv1_b;   // [out, in, 3, 3]
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> conv2_w, conv2_b;   // [out, out, 3, 3]
    std::vector<float> skip_w, skip_b;     // [out, in, 1, 1] when in != out
};

struct ZImageVaeAttnWeights {
    int channels = 0;
    std::vector<float> norm_w, norm_b;
    std::vector<float> q_w, q_b;
    std::vector<float> k_w, k_b;
    std::vector<float> v_w, v_b;
    std::vector<float> proj_w, proj_b;
};

struct ZImageVaeUpBlockWeights {
    std::vector<ZImageResBlockWeights> resnets;
    bool has_upsample = false;
    std::vector<float> upsample_conv_w, upsample_conv_b; // [out, out, 3, 3]
};

struct ZImageVAEWeights {
    std::vector<float> post_quant_w, post_quant_b; // optional [latent_ch, latent_ch, 1, 1]
    std::vector<float> conv_in_w, conv_in_b;       // [ch_top, latent_ch, 3, 3]
    ZImageResBlockWeights mid_res1;
    ZImageVaeAttnWeights mid_attn;
    ZImageResBlockWeights mid_res2;
    std::vector<ZImageVaeUpBlockWeights> up_blocks;
    std::vector<float> conv_norm_out_w, conv_norm_out_b;
    std::vector<float> conv_out_w, conv_out_b;     // [3, base_ch, 3, 3]
};

class ZImageVAE {
public:
    explicit ZImageVAE(ZImageConfig cfg = {}, ZImageVAEWeights weights = {});

    const ZImageConfig& config() const { return cfg_; }
    const ZImageVAEWeights& weights() const { return w_; }

    /// Decode NCHW latent [vae_latent_channels, latent_h, latent_w] -> d_rgb_nchw [3, H, W].
    bool decode(const float* d_latent, int latent_h, int latent_w,
                float* d_rgb_nchw, cudaStream_t s) const;

    /// Convert NCHW [-1, 1] float RGB on device to interleaved [H, W, 3] uint8 on host.
    static bool to_rgb_u8(const float* d_rgb_nchw, int height, int width,
                          std::vector<uint8_t>& rgb_out, cudaStream_t s);

private:
    ZImageConfig cfg_;
    ZImageVAEWeights w_;
};

class ZImagePipeline {
public:
    ZImagePipeline() = default;
    ZImagePipeline(ZImageConfig cfg, ZImageDiTWeights dit_w, ZImageVAEWeights vae_w);

    /// Load Z-Image-Turbo config and weights from a .basalt / .caldera diffusion pack.
    bool load_pack(const std::string& path, std::string& err);

    /// Generate an RGB PNG image from `seed` and caption features `d_cap_feats` [text_len, cap_feat_dim].
    bool generate_png(uint64_t seed, int width, int height, int num_steps,
                      const float* d_cap_feats, int text_len,
                      std::vector<uint8_t>& png_bytes, cudaStream_t s) const;

    const ZImageConfig& config() const { return cfg_; }
    const ZImageDiT& dit() const { return *dit_; }
    const ZImageVAE& vae() const { return *vae_; }

private:
    ZImageConfig cfg_;
    std::unique_ptr<ZImageDiT> dit_;
    std::unique_ptr<ZImageVAE> vae_;
};

}  // namespace basalt::diffusion
