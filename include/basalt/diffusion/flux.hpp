#pragma once
// basalt/diffusion/flux.hpp - FLUX.1-schnell / FLUX.1-dev MMDiT configuration, FlowMatch shifting,
// 3D axial RoPE index builder, and timestep/guidance embedding helpers.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::diffusion {

enum class FluxVariant {
    Schnell,
    Dev,
};

struct FluxConfig {
    FluxVariant variant = FluxVariant::Schnell;
    int num_layers = 19;               // dual-stream MMDiT blocks
    int num_single_layers = 38;        // single-stream MMDiT blocks
    int hidden_size = 3072;            // num_attention_heads * attention_head_dim
    int num_attention_heads = 24;
    int attention_head_dim = 128;
    int latent_channels = 16;          // VAE latent channels before 2x2 packing
    int patch_size = 2;                // 2x2 spatial packing -> 64 channels
    int in_channels = 64;              // 16 * 2 * 2
    int out_channels = 64;             // 16 * 2 * 2
    int vae_scale_factor = 8;
    int joint_attention_dim = 4096;    // T5-XXL text hidden size
    int pooled_projection_dim = 768;   // CLIP-L pooled hidden size
    float mlp_ratio = 4.0f;
    float rope_theta = 10000.0f;
    std::array<int, 3> axes_dims_rope = {16, 56, 56};  // (t, y, x), sum == 128

    // Schedule & guidance defaults
    bool guidance_embeds = false;      // false for schnell, true for dev
    int default_num_steps = 4;         // 4 for schnell, 50 (or 28) for dev
    float default_guidance_scale = 0.0f;
    int base_image_seq_len = 256;
    int max_image_seq_len = 4096;
    float base_shift = 0.5f;
    float max_shift = 1.15f;

    static FluxConfig schnell() {
        FluxConfig cfg;
        cfg.variant = FluxVariant::Schnell;
        cfg.guidance_embeds = false;
        cfg.default_num_steps = 4;
        cfg.default_guidance_scale = 0.0f;
        return cfg;
    }

    static FluxConfig dev() {
        FluxConfig cfg;
        cfg.variant = FluxVariant::Dev;
        cfg.guidance_embeds = true;
        cfg.default_num_steps = 50;
        cfg.default_guidance_scale = 3.5f;
        return cfg;
    }

    int packed_height(int image_height) const {
        return image_height / (vae_scale_factor * patch_size);
    }

    int packed_width(int image_width) const {
        return image_width / (vae_scale_factor * patch_size);
    }

    int packed_seq_len(int image_height, int image_width) const {
        return packed_height(image_height) * packed_width(image_width);
    }
};

/// FLUX.1 shifted FlowMatch schedule function:
///   sigma <= 0 -> 0, sigma >= 1 -> 1,
///   else exp(mu) / (exp(mu) + (1 / sigma - 1)^sigma_power).
float flux_time_shift(float mu, float sigma, float sigma_power = 1.0f);

/// Computes dynamic log-shift `mu` from packed image sequence length.
float flux_compute_mu(int image_seq_len, int base_seq_len = 256, int max_seq_len = 4096,
                      float base_shift = 0.5f, float max_shift = 1.15f);

/// Builds the shifted sigma schedule of length `num_steps + 1` from 1.0 down to 0.0.
std::vector<float> flux_schedule(int num_steps, int image_seq_len, const FluxConfig& cfg = FluxConfig::schnell());

/// Builds 3D axial RoPE (t, y, x) position IDs for `txt_len` text tokens: all zeros [txt_len, 3].
std::vector<float> flux_txt_rope_ids(int txt_len);

/// Builds 3D axial RoPE (t, y, x) position IDs for `h_patch * w_patch` image tokens:
/// (0, y, x) in row-major order [h_patch * w_patch, 3].
std::vector<float> flux_img_rope_ids(int h_patch, int w_patch);

/// Concatenated [txt_ids; img_ids] of shape [(txt_len + h_patch * w_patch), 3] for `launch_rope_3d`.
std::vector<float> flux_rope_ids(int txt_len, int h_patch, int w_patch);

/// Sinusoidal timestep / guidance embedding matching FLUX Timesteps(dim=256, flip_sin_to_cos=True).
/// Output layout: [cos(t * freq[0..dim/2-1]), sin(t * freq[0..dim/2-1])].
std::vector<float> flux_timestep_embedding(float t, int dim = 256, float max_period = 10000.0f);

/// Resolves effective guidance value for FLUX.1-schnell (always 0.0f) vs FLUX.1-dev.
float flux_guidance_value(const FluxConfig& cfg, float requested_guidance = -1.0f);

}  // namespace basalt::diffusion
