#pragma once
// basalt/audio/qwen3_tts.hpp - Qwen3-TTS (12Hz RVQ speech tokenizer & 24kHz codec decoder).

#include "basalt/audio/snac.hpp"
#include "basalt/audio/wav.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::audio {

constexpr int kQwen3TtsFrameRateHz = 12;
constexpr int kQwen3TtsSampleRate = 24000;
constexpr int kQwen3TtsSamplesPerFrame = kQwen3TtsSampleRate / kQwen3TtsFrameRateHz;  // 2000
constexpr int kQwen3TtsNumCodebooks = 16;
constexpr int kQwen3TtsCodebookSize = 2048;
constexpr int kQwen3TtsLatentDim = 1024;

struct Qwen3TtsConfig {
    int frame_rate_hz = kQwen3TtsFrameRateHz;
    int sample_rate = kQwen3TtsSampleRate;
    int samples_per_frame = kQwen3TtsSamplesPerFrame;
    int num_codebooks = kQwen3TtsNumCodebooks;
    int codebook_size = kQwen3TtsCodebookSize;
    int latent_dim = kQwen3TtsLatentDim;

    // Dual-track text + codec token IDs
    int text_vocab_size = 151936;
    int codec_vocab_size = 3072;
    int32_t codec_pad_id = 2148;
    int32_t codec_bos_id = 2149;
    int32_t codec_eos_id = 2150;
    int32_t codec_think_id = 2154;
    int32_t codec_nothink_id = 2155;

    std::vector<int> upsample_rates = {8, 5, 5, 5, 2};  // product == 2000
    std::vector<int> dilations = {1, 3, 9};

    int total_upsample_factor() const {
        int factor = 1;
        for (int r : upsample_rates) factor *= r;
        return factor;
    }
};

struct Qwen3TtsFrame {
    int32_t text_token_id = 0;
    int32_t codec_tokens[kQwen3TtsNumCodebooks] = {};
};

struct Qwen3TtsDecoderWeights {
    Conv1DWeights in_conv;
    std::vector<DecoderBlockWeights> blocks;
    std::vector<float> out_snake_alpha;
    Conv1DWeights out_conv;
};

/// Sums `cfg.num_codebooks` (16) RVQ codebook embeddings into channel-first frame latents `[latent_dim, n_frames]`.
/// `codes` is `[n_frames, cfg.num_codebooks]` row-major.
/// `codebooks` has `cfg.num_codebooks` pointers, each pointing to `[cfg.codebook_size, cfg.latent_dim]` floats.
bool qwen3_tts_rvq_sum(const int32_t* codes, size_t n_frames, const float* const* codebooks,
                       const Qwen3TtsConfig& cfg, std::vector<float>& latents_out,
                       std::string& err);

/// Convenience overload taking `std::vector<std::vector<float>>` codebooks.
bool qwen3_tts_rvq_sum(const std::vector<Qwen3TtsFrame>& frames,
                       const std::vector<std::vector<float>>& codebooks,
                       const Qwen3TtsConfig& cfg, std::vector<float>& latents_out,
                       std::string& err);

/// Initializes deterministic synthetic decoder weights for testing 12Hz -> 24kHz upsampling.
void init_synthetic_qwen3_tts_weights(const Qwen3TtsConfig& cfg, Qwen3TtsDecoderWeights& out,
                                      int decoder_dim = 64, float fill_scale = 0.01f);

/// Decodes 12Hz channel-first frame latents `[cfg.latent_dim, n_frames]` into 24kHz float PCM
/// (`n_frames * cfg.samples_per_frame` samples) via residual Conv1d + Snake1D upsample blocks.
bool qwen3_tts_upsample_decode(const float* latents, size_t n_frames,
                               const Qwen3TtsDecoderWeights& weights, const Qwen3TtsConfig& cfg,
                               std::vector<float>& pcm_out, std::string& err);

/// Encodes Qwen3-TTS 24kHz float PCM samples into a 16-bit PCM WAV buffer.
inline std::vector<uint8_t> qwen3_tts_encode_wav_pcm16(const std::vector<float>& pcm,
                                                       uint32_t sample_rate = kQwen3TtsSampleRate) {
    return encode_wav_pcm16(pcm.data(), pcm.size(), sample_rate, 1);
}

}  // namespace basalt::audio
