#pragma once
// basalt/audio/kokoro.hpp - Kokoro-82M (StyleTTS2 + iSTFTNet, 24kHz) foundations.

#include "basalt/audio/wav.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::audio {

constexpr int kKokoroVocabSize = 178;
constexpr int kKokoroStyleDim = 256;
constexpr int kKokoroHiddenDim = 512;
constexpr int kKokoroSampleRate = 24000;
constexpr int kKokoroIstftNfft = 20;
constexpr int kKokoroIstftHopSize = 5;
constexpr size_t kKokoroMaxStyleIndex = 509;
constexpr int32_t kKokoroBosEosTokenId = 0;

struct KokoroConfig {
    int vocab_size = kKokoroVocabSize;
    int style_dim = kKokoroStyleDim;
    int hidden_dim = kKokoroHiddenDim;
    int sample_rate = kKokoroSampleRate;
    int istft_n_fft = kKokoroIstftNfft;
    int istft_hop_size = kKokoroIstftHopSize;
    std::vector<int> upsample_rates = {10, 6};
    size_t max_style_index = kKokoroMaxStyleIndex;
    int32_t bos_eos_token_id = kKokoroBosEosTokenId;
};

/// Looks up a Unicode codepoint in the 178-entry Kokoro IPA phoneme table.
/// Returns the token ID in [1, vocab_size - 1], or -1 if the codepoint is not in the table.
int32_t kokoro_vocab_lookup(uint32_t codepoint);

/// Tokenizes a UTF-8 IPA phoneme string into Kokoro token IDs with leading BOS=0 and trailing EOS=0.
/// Unrecognized codepoints are skipped.
std::vector<int32_t> kokoro_tokenize_phonemes(const std::string& phonemes,
                                              int vocab_size = kKokoroVocabSize);

/// Selects a length-indexed style vector from a voicepack table:
/// `voice_table[min(phoneme_len, min(509, num_entries - 1))]` of length `style_dim`.
/// Returns an empty vector if `voice_table == nullptr`, `num_entries == 0`, or `style_dim <= 0`.
std::vector<float> kokoro_select_style_vec(const float* voice_table, size_t num_entries,
                                           size_t phoneme_len, int style_dim = kKokoroStyleDim);

/// Computes forward STFT with a periodic Hann window for `[n_fft / 2 + 1, n_frames]` magnitude and phase.
/// When `center` is false, frames are extracted without padding (`n_samples >= n_fft`).
/// When `center` is true, zero-pads `n_fft / 2` on both sides before framing.
bool kokoro_stft_analyze(const float* pcm, size_t n_samples, int n_fft, int hop_size,
                         std::vector<float>& magnitude_out, std::vector<float>& phase_out,
                         int& n_frames_out, bool center = false);

/// Synthesizes 24kHz float PCM from `[n_fft / 2 + 1, n_frames]` magnitude and phase spectrograms
/// via overlap-add iSTFT with a periodic Hann window and COLA normalization.
/// When `center` is false, output length is `(n_frames - 1) * hop_size + n_fft`.
/// When `center` is true, trims `n_fft / 2` from both ends, yielding `(n_frames - 1) * hop_size`.
bool kokoro_istft_synthesize(const float* magnitude, const float* phase, int n_frames,
                             int n_fft, int hop_size, std::vector<float>& pcm_out,
                             bool center = false);

/// Encodes Kokoro 24kHz float PCM samples into a 16-bit PCM WAV buffer.
inline std::vector<uint8_t> kokoro_encode_wav_pcm16(const std::vector<float>& pcm,
                                                    uint32_t sample_rate = kKokoroSampleRate) {
    return encode_wav_pcm16(pcm.data(), pcm.size(), sample_rate, 1);
}

}  // namespace basalt::audio
