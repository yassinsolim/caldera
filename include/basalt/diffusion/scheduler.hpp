// include/basalt/diffusion/scheduler.hpp - Flow-Matching Euler scheduler and deterministic Philox noise.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::diffusion {

struct FlowMatchConfig {
    int num_train_timesteps = 1000;
    float shift = 3.0f;
    bool use_dynamic_shifting = false;
    float base_shift = 0.5f;
    float max_shift = 1.15f;
    int base_image_seq_len = 256;
    int max_image_seq_len = 4096;
};

class FlowMatchEulerScheduler {
public:
    explicit FlowMatchEulerScheduler(FlowMatchConfig cfg = {});

    /// Configure the inference schedule for `num_steps` and optional `image_seq_len`
    /// (used when `cfg_.use_dynamic_shifting` is true).
    void set_timesteps(int num_steps, int image_seq_len = 0);

    /// Compute the shifted sigma for a raw sigma in [0, 1].
    static float apply_shift(float sigma, float shift);

    /// Compute dynamic shift mu = exp(linear_interp(base_shift, max_shift, image_seq_len)).
    float compute_dynamic_shift(int image_seq_len) const;

    /// Perform one Euler ODE step:
    ///   prev_sample[i] = sample[i] + (sigmas_[step_idx + 1] - sigmas_[step_idx]) * model_output[i]
    void step(const float* model_output, int step_idx, const float* sample,
              float* prev_sample, size_t n) const;

    int num_steps() const { return num_steps_; }
    float active_shift() const { return active_shift_; }
    const std::vector<float>& sigmas() const { return sigmas_; }
    const std::vector<float>& timesteps() const { return timesteps_; }

private:
    FlowMatchConfig cfg_;
    int num_steps_ = 0;
    float active_shift_ = 1.0f;
    std::vector<float> sigmas_;     // length: num_steps + 1 (ends with 0.0f)
    std::vector<float> timesteps_;  // length: num_steps (sigma * num_train_timesteps)
};

/// Deterministic Philox4x32-10 + Box-Muller Gaussian N(0, 1) latent noise generator.
void generate_latent_noise(uint64_t seed, size_t n, float* out);

}  // namespace basalt::diffusion
