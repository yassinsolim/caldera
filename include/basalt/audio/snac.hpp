#pragma once
// basalt/audio/snac.hpp - SNAC 24kHz neural audio decoder and Orpheus-3B token parser.

#include "basalt/core/model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::audio {

constexpr int32_t kOrpheusAudioTokenBase = 128266;
constexpr int32_t kSnacCodebookSize = 4096;
constexpr int kSnacSampleRate = 24000;

struct OrpheusFrame {
    int32_t level0 = 0;          ///< 1 coarse token per frame
    int32_t level1[2] = {0, 0};  ///< 2 mid tokens per frame
    int32_t level2[4] = {0, 0, 0, 0};  ///< 4 fine tokens per frame
};

/// Parses 7 Orpheus-3B `<custom_token_N>` IDs (with offsets `128266 + 4096*k`) into a 3-level SNAC frame.
/// Returns false if any token ID falls outside `[128266 + 4096*k, 128266 + 4096*(k+1))`.
bool parse_orpheus_frame(const int32_t token_ids[7], OrpheusFrame& out);

/// Parses a sequence of Orpheus token IDs into complete 7-token frames.
/// Returns the number of frames appended to `frames`.
size_t parse_orpheus_tokens(const int32_t* tokens, size_t n_tokens, std::vector<OrpheusFrame>& frames);

struct SnacConfig {
    int sample_rate = kSnacSampleRate;
    int codebook_size = kSnacCodebookSize;
    int latent_dim = 768;
    int decoder_dim = 1024;
    std::vector<int> rates = {8, 8, 4, 2};
    std::vector<int> dilations = {1, 3, 9};
    bool causal = false;

    int samples_per_frame() const {
        int upsample = 4;  // 4 fine tokens per frame
        for (int r : rates) upsample *= r;
        return upsample;
    }
};

namespace snac_ops {

/// Channel-first `[C, L]` Snake1D activation: `x + sin^2(alpha * x) / alpha`.
void snake1d(const float* x, const float* alpha, float* y, int channels, int length);

/// Channel-first `[C, L]` 1D convolution with explicit left/right padding.
/// `weight` layout: `[out_ch, in_ch / groups, kernel]`, `bias` may be nullptr.
void conv1d(const float* x, int in_ch, int len, const float* weight, const float* bias,
            int out_ch, int kernel, int stride, int pad_left, int pad_right,
            int dilation, int groups, float* y);

/// Channel-first `[C, L]` 1D transposed convolution.
/// `weight` layout: `[in_ch, out_ch, kernel]`, `bias` may be nullptr.
/// Output length is `(len - 1) * stride - 2 * padding + kernel`.
void conv_transpose1d(const float* x, int in_ch, int len, const float* weight, const float* bias,
                      int out_ch, int kernel, int stride, int padding, float* y);

}  // namespace snac_ops

struct Conv1DWeights {
    int in_ch = 0;
    int out_ch = 0;
    int kernel = 0;
    int groups = 1;
    std::vector<float> weight;  ///< Conv1d: [out_ch, in_ch/groups, kernel]; ConvTranspose1d: [in_ch, out_ch, kernel]
    std::vector<float> bias;    ///< [out_ch] (optional)
};

struct ResidualUnitWeights {
    std::vector<float> snake1_alpha;
    Conv1DWeights conv1;
    std::vector<float> snake2_alpha;
    Conv1DWeights conv2;
};

struct DecoderBlockWeights {
    std::vector<float> snake_alpha;
    Conv1DWeights up_conv;
    std::vector<ResidualUnitWeights> res_units;
};

class SnacDecoder {
public:
    SnacDecoder() = default;

    /// Loads the `audio/codec` GGUF from `range` (a standalone GGUF or a `.basalt` v2 pack section).
    bool open(const core::FileRange& range, std::string& err);

    /// Convenience overload reading the `"audio/codec"` section from an open `ModelFile`.
    bool open(const core::ModelFile& mf, std::string& err);

    /// Initializes deterministic synthetic weights for testing without an external file.
    void init_synthetic(const SnacConfig& cfg, float fill_scale = 0.01f);

    void release();

    bool loaded() const { return loaded_; }
    const SnacConfig& config() const { return cfg_; }

    /// Decodes `frames` into normalized PCM float samples in `[-1, 1]` at `config().sample_rate`.
    bool decode_frames(const std::vector<OrpheusFrame>& frames, std::vector<float>& pcm_out,
                       std::string& err) const;

    /// Parses Orpheus token IDs and decodes complete frames into `pcm_out`.
    bool decode_tokens(const int32_t* tokens, size_t n_tokens, std::vector<float>& pcm_out,
                       std::string& err) const;

private:
    SnacConfig cfg_;
    bool loaded_ = false;
    std::vector<float> codebooks_[3];  ///< [codebook_size, latent_dim]
    Conv1DWeights in_conv_;
    std::vector<DecoderBlockWeights> blocks_;
    std::vector<float> out_snake_alpha_;
    Conv1DWeights out_conv_;
};

}  // namespace basalt::audio
