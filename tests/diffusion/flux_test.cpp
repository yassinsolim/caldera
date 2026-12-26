// tests/diffusion/flux_test.cpp - unit tests for FLUX.1-schnell / FLUX.1-dev config, shifting, and 3D axial RoPE.
#include "basalt/diffusion/flux.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::diffusion;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("flux %-64s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}

bool near(float a, float b, float eps = 1e-5f) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

void test_flux_configs() {
    const auto schnell = FluxConfig::schnell();
    check(schnell.variant == FluxVariant::Schnell, "schnell variant");
    check(schnell.num_layers == 19 && schnell.num_single_layers == 38, "schnell 19 dual + 38 single blocks");
    check(schnell.hidden_size == 3072 && schnell.num_attention_heads == 24 && schnell.attention_head_dim == 128,
          "schnell 3072 hidden, 24 heads, 128 head_dim");
    check(schnell.latent_channels == 16 && schnell.patch_size == 2 && schnell.in_channels == 64,
          "schnell 16-channel packed 2x2 latent (in_channels=64)");
    check(!schnell.guidance_embeds && schnell.default_num_steps == 4, "schnell 4-step guidance-free");
    check(schnell.axes_dims_rope[0] + schnell.axes_dims_rope[1] + schnell.axes_dims_rope[2] == schnell.attention_head_dim,
          "axes_dims_rope sums to attention_head_dim (128)");
    check(schnell.packed_seq_len(1024, 1024) == 4096, "1024x1024 packed_seq_len == 4096");

    const auto dev = FluxConfig::dev();
    check(dev.variant == FluxVariant::Dev, "dev variant");
    check(dev.num_layers == 19 && dev.num_single_layers == 38, "dev 19 dual + 38 single blocks");
    check(dev.guidance_embeds && near(dev.default_guidance_scale, 3.5f), "dev guidance-distilled (3.5)");
    check(near(flux_guidance_value(schnell, 7.5f), 0.0f), "schnell ignores requested guidance");
    check(near(flux_guidance_value(dev, -1.0f), 3.5f), "dev defaults to 3.5 guidance");
    check(near(flux_guidance_value(dev, 4.0f), 4.0f), "dev honors explicit guidance");
}

void test_time_shift_and_schedule() {
    const float mu = flux_compute_mu(4096);
    check(near(mu, 1.15f), "mu at 4096 tokens == max_shift (1.15)");
    check(near(flux_compute_mu(256), 0.5f), "mu at 256 tokens == base_shift (0.5)");

    check(near(flux_time_shift(mu, 0.0f), 0.0f), "flux_time_shift(mu, 0) == 0");
    check(near(flux_time_shift(mu, 1.0f), 1.0f), "flux_time_shift(mu, 1) == 1");

    float prev = 0.0f;
    bool mono = true;
    bool shifted_up = true;
    for (int i = 1; i < 20; ++i) {
        const float t = static_cast<float>(i) / 20.0f;
        const float s = flux_time_shift(mu, t);
        if (!(s > prev)) mono = false;
        if (!(s > t)) shifted_up = false;  // mu > 0 shifts sigmas upward
        prev = s;
    }
    check(mono, "flux_time_shift is strictly monotonically increasing on [0, 1]");
    check(shifted_up, "flux_time_shift(mu > 0) shifts sigmas > t");

    const auto sched4 = flux_schedule(4, 4096, FluxConfig::schnell());
    bool sched_ok = sched4.size() == 5 && near(sched4.front(), 1.0f) && near(sched4.back(), 0.0f);
    for (size_t i = 0; i + 1 < sched4.size(); ++i) {
        if (!(sched4[i] > sched4[i + 1])) sched_ok = false;
    }
    check(sched_ok, "flux_schedule(4, 4096) has 5 monotonically decreasing sigmas 1->0");
}

void test_3d_axial_rope_ids() {
    const int txt_len = 8;
    const int h_patch = 4;
    const int w_patch = 6;
    const auto ids = flux_rope_ids(txt_len, h_patch, w_patch);
    const size_t total_tokens = static_cast<size_t>(txt_len + h_patch * w_patch);
    check(ids.size() == total_tokens * 3u, "flux_rope_ids shape [(txt + h*w), 3]");

    bool txt_zero = true;
    for (int i = 0; i < txt_len * 3; ++i) {
        if (ids[static_cast<size_t>(i)] != 0.0f) txt_zero = false;
    }
    check(txt_zero, "text token RoPE IDs are all (0, 0, 0)");

    bool img_ok = true;
    for (int y = 0; y < h_patch; ++y) {
        for (int x = 0; x < w_patch; ++x) {
            const size_t idx = (static_cast<size_t>(txt_len) + static_cast<size_t>(y) * w_patch + x) * 3u;
            if (ids[idx + 0] != 0.0f || ids[idx + 1] != static_cast<float>(y) ||
                ids[idx + 2] != static_cast<float>(x)) {
                img_ok = false;
            }
        }
    }
    check(img_ok, "image token RoPE IDs encode (0, y, x) in row-major order");

    const auto emb = flux_timestep_embedding(500.0f, 256);
    check(emb.size() == 256, "flux_timestep_embedding returns 256 floats");
    // cos^2(theta) + sin^2(theta) == 1 for each frequency pair
    bool unit_pairs = true;
    for (int i = 0; i < 128; ++i) {
        const float c = emb[static_cast<size_t>(i)];
        const float s = emb[static_cast<size_t>(128 + i)];
        if (!near(c * c + s * s, 1.0f, 1e-4f)) unit_pairs = false;
    }
    check(unit_pairs, "flux_timestep_embedding cos/sin pairs have unit norm");
}

}  // namespace

int main() {
    test_flux_configs();
    test_time_shift_and_schedule();
    test_3d_axial_rope_ids();
    return failures ? 1 : 0;
}
