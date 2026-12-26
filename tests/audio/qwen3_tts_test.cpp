// tests/audio/qwen3_tts_test.cpp - unit tests for Qwen3-TTS 12Hz RVQ summation, upsampling, and WAV export.
#include "basalt/audio/mel.hpp"
#include "basalt/audio/qwen3_tts.hpp"
#include "basalt/audio/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::audio;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("qwen3_tts %-59s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}

void test_config_defaults() {
    const Qwen3TtsConfig cfg;
    check(cfg.frame_rate_hz == 12, "Qwen3TtsConfig frame_rate_hz == 12");
    check(cfg.sample_rate == 24000, "Qwen3TtsConfig sample_rate == 24000");
    check(cfg.samples_per_frame == 2000, "Qwen3TtsConfig samples_per_frame == 2000");
    check(cfg.num_codebooks == 16, "Qwen3TtsConfig num_codebooks == 16");
    check(cfg.codebook_size == 2048, "Qwen3TtsConfig codebook_size == 2048");
    check(cfg.latent_dim == 1024, "Qwen3TtsConfig latent_dim == 1024");
    check(cfg.total_upsample_factor() == 2000, "Qwen3TtsConfig upsample product == 2000");
}

void test_rvq_summation() {
    const Qwen3TtsConfig cfg;
    const size_t cb_elems = static_cast<size_t>(cfg.codebook_size) * static_cast<size_t>(cfg.latent_dim);
    std::vector<std::vector<float>> codebooks(static_cast<size_t>(cfg.num_codebooks),
                                              std::vector<float>(cb_elems, 0.0f));
    for (int q = 0; q < cfg.num_codebooks; ++q) {
        for (int c = 0; c < cfg.codebook_size; ++c) {
            for (int d = 0; d < cfg.latent_dim; ++d) {
                codebooks[static_cast<size_t>(q)][static_cast<size_t>(c) * static_cast<size_t>(cfg.latent_dim) +
                                                  static_cast<size_t>(d)] =
                    static_cast<float>(q + 1) * 0.01f + static_cast<float>(c) * 0.0001f +
                    static_cast<float>(d) * 1e-6f;
            }
        }
    }

    std::vector<Qwen3TtsFrame> frames(3);
    for (size_t t = 0; t < frames.size(); ++t) {
        frames[t].text_token_id = static_cast<int32_t>(100 + t);
        for (int q = 0; q < cfg.num_codebooks; ++q) {
            frames[t].codec_tokens[q] = static_cast<int32_t>((t * 17 + static_cast<size_t>(q) * 31) %
                                                             static_cast<size_t>(cfg.codebook_size));
        }
    }

    std::vector<float> latents;
    std::string err;
    check(qwen3_tts_rvq_sum(frames, codebooks, cfg, latents, err),
          "qwen3_tts_rvq_sum succeeds on 3 frames x 16 codebooks");
    check(latents.size() == static_cast<size_t>(cfg.latent_dim) * frames.size(),
          "qwen3_tts_rvq_sum output shape is [1024, 3]");

    // Verify exact summation for every (d, t)
    float max_err = 0.0f;
    for (size_t t = 0; t < frames.size(); ++t) {
        for (int d = 0; d < cfg.latent_dim; ++d) {
            double ref = 0.0;
            for (int q = 0; q < cfg.num_codebooks; ++q) {
                const int32_t code = frames[t].codec_tokens[q];
                ref += static_cast<double>(
                    codebooks[static_cast<size_t>(q)][static_cast<size_t>(code) * static_cast<size_t>(cfg.latent_dim) +
                                                      static_cast<size_t>(d)]);
            }
            const float got = latents[static_cast<size_t>(d) * frames.size() + t];
            max_err = std::max(max_err, std::abs(got - static_cast<float>(ref)));
        }
    }
    check(max_err < 1e-5f, "qwen3_tts_rvq_sum matches reference 16-codebook sum");

    // Reject out-of-range code
    auto bad_frames = frames;
    bad_frames[1].codec_tokens[15] = cfg.codebook_size;
    check(!qwen3_tts_rvq_sum(bad_frames, codebooks, cfg, latents, err),
          "qwen3_tts_rvq_sum rejects out-of-range codebook token");
}

void test_upsample_decode_and_wav() {
    const Qwen3TtsConfig cfg;
    Qwen3TtsDecoderWeights weights;
    init_synthetic_qwen3_tts_weights(cfg, weights, 64, 0.01f);

    const size_t n_frames = 2;  // 2 frames at 12Hz -> 4000 samples at 24kHz
    std::vector<float> latents(static_cast<size_t>(cfg.latent_dim) * n_frames, 0.0f);
    for (size_t i = 0; i < latents.size(); ++i) {
        latents[i] = 0.05f * std::sin(0.01f * static_cast<float>(i));
    }

    std::vector<float> pcm;
    std::string err;
    check(qwen3_tts_upsample_decode(latents.data(), n_frames, weights, cfg, pcm, err),
          "qwen3_tts_upsample_decode succeeds on 2 frames");
    check(pcm.size() == n_frames * static_cast<size_t>(cfg.samples_per_frame),
          "12Hz -> 24kHz upsample outputs n_frames * 2000 samples (4000)");

    bool all_finite = true;
    for (float s : pcm) {
        if (!std::isfinite(s) || s < -1.0f || s > 1.0f) {
            all_finite = false;
            break;
        }
    }
    check(all_finite, "upsampled 24kHz PCM is finite and bounded in [-1, 1]");

    const std::vector<uint8_t> wav = qwen3_tts_encode_wav_pcm16(pcm, static_cast<uint32_t>(cfg.sample_rate));
    WavAudio decoded;
    check(decode_wav_mono_f32(wav.data(), wav.size(), decoded, static_cast<uint32_t>(cfg.sample_rate)),
          "24kHz Qwen3-TTS WAV decodes cleanly");
    check(decoded.sample_rate == 24000 && decoded.channels == 1 && decoded.bits_per_sample == 16,
          "decoded Qwen3-TTS WAV metadata is 24kHz mono PCM16");
    check(decoded.samples.size() == pcm.size(),
          "decoded Qwen3-TTS WAV sample count matches PCM length");
}

}  // namespace

int main() {
    test_config_defaults();
    test_rvq_summation();
    test_upsample_decode_and_wav();
    if (failures) {
        std::printf("qwen3_tts_test: FAILED\n");
        return 1;
    }
    std::printf("qwen3_tts_test: ALL PASSED\n");
    return 0;
}
