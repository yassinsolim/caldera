// src/diffusion/flux.cpp - FLUX.1-schnell / FLUX.1-dev MMDiT core helpers.
#include "basalt/diffusion/flux.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::diffusion {

float flux_time_shift(float mu, float sigma, float sigma_power) {
    if (sigma <= 0.0f) return 0.0f;
    if (sigma >= 1.0f) return 1.0f;
    const double exp_mu = std::exp(static_cast<double>(mu));
    const double term = std::pow(1.0 / static_cast<double>(sigma) - 1.0, static_cast<double>(sigma_power));
    return static_cast<float>(exp_mu / (exp_mu + term));
}

float flux_compute_mu(int image_seq_len, int base_seq_len, int max_seq_len,
                      float base_shift, float max_shift) {
    const float x1 = static_cast<float>(base_seq_len);
    const float x2 = static_cast<float>(max_seq_len);
    const float m = (x2 > x1) ? (max_shift - base_shift) / (x2 - x1) : 0.0f;
    const float b = base_shift - m * x1;
    const float clamped = std::clamp(static_cast<float>(image_seq_len), x1, x2);
    return clamped * m + b;
}

std::vector<float> flux_schedule(int num_steps, int image_seq_len, const FluxConfig& cfg) {
    if (num_steps <= 0) {
        throw std::invalid_argument("flux_schedule: num_steps must be > 0");
    }
    const float mu = flux_compute_mu(image_seq_len, cfg.base_image_seq_len, cfg.max_image_seq_len,
                                     cfg.base_shift, cfg.max_shift);
    std::vector<float> sigmas(static_cast<size_t>(num_steps) + 1);
    const float sigma_min = 1.0f / static_cast<float>(num_steps);
    for (int i = 0; i < num_steps; ++i) {
        const float raw = (num_steps == 1)
                              ? 1.0f
                              : 1.0f - static_cast<float>(i) * (1.0f - sigma_min) /
                                           static_cast<float>(num_steps - 1);
        sigmas[static_cast<size_t>(i)] = flux_time_shift(mu, raw, 1.0f);
    }
    sigmas[static_cast<size_t>(num_steps)] = 0.0f;
    return sigmas;
}

std::vector<float> flux_txt_rope_ids(int txt_len) {
    if (txt_len < 0) {
        throw std::invalid_argument("flux_txt_rope_ids: txt_len must be >= 0");
    }
    return std::vector<float>(static_cast<size_t>(txt_len) * 3u, 0.0f);
}

std::vector<float> flux_img_rope_ids(int h_patch, int w_patch) {
    if (h_patch < 0 || w_patch < 0) {
        throw std::invalid_argument("flux_img_rope_ids: h_patch and w_patch must be >= 0");
    }
    const size_t n = static_cast<size_t>(h_patch) * static_cast<size_t>(w_patch);
    std::vector<float> ids(n * 3u, 0.0f);
    for (int y = 0; y < h_patch; ++y) {
        for (int x = 0; x < w_patch; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w_patch) + static_cast<size_t>(x)) * 3u;
            ids[idx + 0] = 0.0f;
            ids[idx + 1] = static_cast<float>(y);
            ids[idx + 2] = static_cast<float>(x);
        }
    }
    return ids;
}

std::vector<float> flux_rope_ids(int txt_len, int h_patch, int w_patch) {
    std::vector<float> out = flux_txt_rope_ids(txt_len);
    std::vector<float> img = flux_img_rope_ids(h_patch, w_patch);
    out.insert(out.end(), img.begin(), img.end());
    return out;
}

std::vector<float> flux_timestep_embedding(float t, int dim, float max_period) {
    if (dim <= 0 || (dim % 2) != 0) {
        throw std::invalid_argument("flux_timestep_embedding: dim must be positive and even");
    }
    const int half = dim / 2;
    const double neg_log_max = -std::log(static_cast<double>(max_period));
    std::vector<float> emb(static_cast<size_t>(dim));
    for (int i = 0; i < half; ++i) {
        const double freq = std::exp(neg_log_max * static_cast<double>(i) / static_cast<double>(half));
        const double arg = static_cast<double>(t) * freq;
        emb[static_cast<size_t>(i)] = static_cast<float>(std::cos(arg));
        emb[static_cast<size_t>(half + i)] = static_cast<float>(std::sin(arg));
    }
    return emb;
}

float flux_guidance_value(const FluxConfig& cfg, float requested_guidance) {
    if (!cfg.guidance_embeds) {
        return 0.0f;
    }
    return (requested_guidance >= 0.0f) ? requested_guidance : cfg.default_guidance_scale;
}

}  // namespace basalt::diffusion
