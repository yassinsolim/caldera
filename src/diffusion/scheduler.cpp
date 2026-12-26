// src/diffusion/scheduler.cpp - Flow-Matching Euler scheduler and deterministic Philox noise.
#include "basalt/diffusion/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::diffusion {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

inline void philox4x32_10(uint32_t ctr[4], uint32_t key[2]) {
    constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
    constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
    constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
    constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

    uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3];
    uint32_t k0 = key[0], k1 = key[1];

    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kPhiloxM0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kPhiloxM1) * c2;
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n1 = static_cast<uint32_t>(p1);
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        const uint32_t n3 = static_cast<uint32_t>(p0);
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }

    ctr[0] = c0;
    ctr[1] = c1;
    ctr[2] = c2;
    ctr[3] = c3;
}

}  // namespace

FlowMatchEulerScheduler::FlowMatchEulerScheduler(FlowMatchConfig cfg) : cfg_(cfg) {}

float FlowMatchEulerScheduler::apply_shift(float sigma, float shift) {
    if (sigma <= 0.0f) return 0.0f;
    if (sigma >= 1.0f) return 1.0f;
    return (shift * sigma) / (1.0f + (shift - 1.0f) * sigma);
}

float FlowMatchEulerScheduler::compute_dynamic_shift(int image_seq_len) const {
    const float x1 = static_cast<float>(cfg_.base_image_seq_len);
    const float x2 = static_cast<float>(cfg_.max_image_seq_len);
    const float m = (x2 > x1) ? (cfg_.max_shift - cfg_.base_shift) / (x2 - x1) : 0.0f;
    const float b = cfg_.base_shift - m * x1;
    const float clamped_len = std::clamp(static_cast<float>(image_seq_len), x1, x2);
    const float mu = clamped_len * m + b;
    return std::exp(mu);
}

void FlowMatchEulerScheduler::set_timesteps(int num_steps, int image_seq_len) {
    if (num_steps <= 0) {
        throw std::invalid_argument("FlowMatchEulerScheduler::set_timesteps: num_steps must be > 0");
    }
    num_steps_ = num_steps;
    active_shift_ = (cfg_.use_dynamic_shifting && image_seq_len > 0)
                        ? compute_dynamic_shift(image_seq_len)
                        : cfg_.shift;

    sigmas_.resize(static_cast<size_t>(num_steps) + 1);
    timesteps_.resize(static_cast<size_t>(num_steps));

    const float sigma_min = 1.0f / static_cast<float>(num_steps);
    for (int i = 0; i < num_steps; ++i) {
        const float raw_sigma = (num_steps == 1)
                                    ? 1.0f
                                    : 1.0f - static_cast<float>(i) * (1.0f - sigma_min) /
                                                 static_cast<float>(num_steps - 1);
        const float shifted = apply_shift(raw_sigma, active_shift_);
        sigmas_[static_cast<size_t>(i)] = shifted;
        timesteps_[static_cast<size_t>(i)] = shifted * static_cast<float>(cfg_.num_train_timesteps);
    }
    sigmas_[static_cast<size_t>(num_steps)] = 0.0f;
}

void FlowMatchEulerScheduler::step(const float* model_output, int step_idx, const float* sample,
                                   float* prev_sample, size_t n) const {
    if (step_idx < 0 || step_idx >= num_steps_) {
        throw std::out_of_range("FlowMatchEulerScheduler::step: step_idx out of range");
    }
    const float dt = sigmas_[static_cast<size_t>(step_idx) + 1] - sigmas_[static_cast<size_t>(step_idx)];
    for (size_t i = 0; i < n; ++i) {
        prev_sample[i] = sample[i] + dt * model_output[i];
    }
}

void generate_latent_noise(uint64_t seed, size_t n, float* out) {
    uint32_t key[2] = {
        static_cast<uint32_t>(seed & 0xFFFFFFFFu),
        static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFu),
    };

    constexpr double kInv2Pow32 = 1.0 / 4294967296.0;
    size_t idx = 0;
    uint64_t block = 0;
    while (idx < n) {
        uint32_t ctr[4] = {
            static_cast<uint32_t>(block & 0xFFFFFFFFu),
            static_cast<uint32_t>((block >> 32) & 0xFFFFFFFFu),
            0u,
            0u,
        };
        philox4x32_10(ctr, key);

        // Two Box-Muller pairs from 4 uint32 outputs.
        for (int p = 0; p < 2 && idx < n; ++p) {
            const double u1 = (static_cast<double>(ctr[2 * p]) + 0.5) * kInv2Pow32;
            const double u2 = (static_cast<double>(ctr[2 * p + 1]) + 0.5) * kInv2Pow32;
            const double r = std::sqrt(-2.0 * std::log(u1));
            const double theta = kTwoPi * u2;
            out[idx++] = static_cast<float>(r * std::cos(theta));
            if (idx < n) {
                out[idx++] = static_cast<float>(r * std::sin(theta));
            }
        }
        ++block;
    }
}

}  // namespace basalt::diffusion
