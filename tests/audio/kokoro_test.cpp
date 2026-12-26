// tests/audio/kokoro_test.cpp - unit tests for Kokoro-82M phoneme tokenizer, style lookup, iSTFT, and WAV export.
#include "basalt/audio/kokoro.hpp"
#include "basalt/audio/mel.hpp"
#include "basalt/audio/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::audio;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("kokoro %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}

void test_config_defaults() {
    const KokoroConfig cfg;
    check(cfg.vocab_size == 178, "KokoroConfig vocab_size == 178");
    check(cfg.style_dim == 256, "KokoroConfig style_dim == 256");
    check(cfg.hidden_dim == 512, "KokoroConfig hidden_dim == 512");
    check(cfg.sample_rate == 24000, "KokoroConfig sample_rate == 24000");
    check(cfg.istft_n_fft == 20 && cfg.istft_hop_size == 5, "KokoroConfig iSTFT n_fft=20 hop_size=5");
    check(cfg.upsample_rates.size() == 2 && cfg.upsample_rates[0] == 10 && cfg.upsample_rates[1] == 6,
          "KokoroConfig upsample_rates == {10, 6}");
}

void test_phoneme_tokenizer() {
    const auto empty_ids = kokoro_tokenize_phonemes("");
    check(empty_ids.size() == 2 && empty_ids[0] == 0 && empty_ids[1] == 0,
          "empty phoneme string produces [BOS=0, EOS=0]");

    // IPA: "həloʊ, wɜːld!"
    const std::string ipa = "h\xC9\x99lo\xCA\x8A, w\xC9\x9C\xCB\x90ld!";
    const auto ids = kokoro_tokenize_phonemes(ipa);
    check(ids.front() == 0 && ids.back() == 0, "IPA token sequence starts and ends with BOS/EOS=0");
    // 13 codepoints in "həloʊ, wɜːld!" + 2 BOS/EOS = 15 tokens
    check(ids.size() == 15, "IPA string tokenizes all 13 IPA/punctuation codepoints");

    bool all_in_range = true;
    for (size_t i = 1; i + 1 < ids.size(); ++i) {
        if (ids[i] <= 0 || ids[i] >= kKokoroVocabSize) {
            all_in_range = false;
        }
    }
    check(all_in_range, "all IPA token IDs fall in [1, 177]");
    check(kokoro_vocab_lookup(0x0259) == 80, "schwa U+0259 maps to ID 80");
    check(kokoro_vocab_lookup(0x028A) == 117, "upsilon U+028A maps to ID 117");
}

void test_style_lookup() {
    constexpr size_t kEntries = 510;
    std::vector<float> table(kEntries * kKokoroStyleDim, 0.0f);
    for (size_t row = 0; row < kEntries; ++row) {
        for (int d = 0; d < kKokoroStyleDim; ++d) {
            table[row * kKokoroStyleDim + static_cast<size_t>(d)] =
                static_cast<float>(row) + 0.001f * static_cast<float>(d);
        }
    }

    const auto v0 = kokoro_select_style_vec(table.data(), kEntries, 0);
    const auto v42 = kokoro_select_style_vec(table.data(), kEntries, 42);
    const auto v509 = kokoro_select_style_vec(table.data(), kEntries, 509);
    const auto v999 = kokoro_select_style_vec(table.data(), kEntries, 999);

    check(v0.size() == kKokoroStyleDim && std::abs(v0[0] - 0.0f) < 1e-6f,
          "style lookup len=0 selects row 0");
    check(v42.size() == kKokoroStyleDim && std::abs(v42[0] - 42.0f) < 1e-6f &&
              std::abs(v42[10] - 42.01f) < 1e-5f,
          "style lookup len=42 selects row 42");
    check(v509.size() == kKokoroStyleDim && std::abs(v509[0] - 509.0f) < 1e-6f,
          "style lookup len=509 selects row 509");
    check(v999.size() == kKokoroStyleDim && std::abs(v999[0] - 509.0f) < 1e-6f,
          "style lookup len=999 clamps to row 509");

    // Smaller voicepack table clamps to num_entries - 1
    const auto v_small = kokoro_select_style_vec(table.data(), 10, 25);
    check(v_small.size() == kKokoroStyleDim && std::abs(v_small[0] - 9.0f) < 1e-6f,
          "style lookup clamps to num_entries - 1 on shorter tables");
    check(kokoro_select_style_vec(nullptr, kEntries, 5).empty(),
          "style lookup returns empty on null voice_table");
}

void test_istft_and_wav_roundtrip() {
    constexpr double kTwoPi = 6.28318530717958647692;
    const KokoroConfig cfg;
    const int n_fft = cfg.istft_n_fft;
    const int hop = cfg.istft_hop_size;

    // 1. Sine wave STFT -> iSTFT reconstruction
    const size_t n_samples = 240;  // 10 ms at 24kHz
    std::vector<float> sine(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        sine[i] = static_cast<float>(0.6 * std::sin(kTwoPi * 1200.0 * static_cast<double>(i) / cfg.sample_rate));
    }

    std::vector<float> mag, phase;
    int n_frames = 0;
    check(kokoro_stft_analyze(sine.data(), sine.size(), n_fft, hop, mag, phase, n_frames, false),
          "kokoro_stft_analyze succeeds on 240-sample sine");

    const int expected_frames = static_cast<int>((n_samples - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1;
    check(n_frames == expected_frames, "STFT produces expected frame count");

    std::vector<float> recon;
    check(kokoro_istft_synthesize(mag.data(), phase.data(), n_frames, n_fft, hop, recon, false),
          "kokoro_istft_synthesize succeeds (center=false)");

    const size_t expected_len = static_cast<size_t>(n_frames - 1) * static_cast<size_t>(hop) + static_cast<size_t>(n_fft);
    check(recon.size() == expected_len, "iSTFT output length matches (n_frames-1)*hop + n_fft");

    bool all_finite = true;
    float max_err = 0.0f;
    for (size_t i = 0; i < recon.size(); ++i) {
        if (!std::isfinite(recon[i])) all_finite = false;
        if (i >= static_cast<size_t>(n_fft) && i + static_cast<size_t>(n_fft) < recon.size()) {
            max_err = std::max(max_err, std::abs(recon[i] - sine[i]));
        }
    }
    check(all_finite, "iSTFT sine output is completely finite");
    check(max_err < 1e-4f, "iSTFT reconstructs 1200Hz sine within 1e-4");

    // 2. Center=true length check
    std::vector<float> mag_c, phase_c, recon_c;
    int n_frames_c = 0;
    check(kokoro_stft_analyze(sine.data(), sine.size(), n_fft, hop, mag_c, phase_c, n_frames_c, true),
          "kokoro_stft_analyze succeeds (center=true)");
    check(kokoro_istft_synthesize(mag_c.data(), phase_c.data(), n_frames_c, n_fft, hop, recon_c, true),
          "kokoro_istft_synthesize succeeds (center=true)");
    check(recon_c.size() == static_cast<size_t>(n_frames_c - 1) * static_cast<size_t>(hop),
          "iSTFT center=true output length matches (n_frames-1)*hop");

    // 3. Impulse reconstruction
    std::vector<float> impulse(120, 0.0f);
    impulse[50] = 1.0f;
    std::vector<float> imp_mag, imp_phase, imp_recon;
    int imp_frames = 0;
    check(kokoro_stft_analyze(impulse.data(), impulse.size(), n_fft, hop, imp_mag, imp_phase, imp_frames, false) &&
              kokoro_istft_synthesize(imp_mag.data(), imp_phase.data(), imp_frames, n_fft, hop, imp_recon, false),
          "iSTFT impulse round-trip succeeds");
    float max_imp_err = 0.0f;
    for (size_t i = 0; i < imp_recon.size(); ++i) {
        max_imp_err = std::max(max_imp_err, std::abs(imp_recon[i] - impulse[i]));
    }
    check(max_imp_err < 1e-4f, "iSTFT reconstructs unit impulse within 1e-4");

    // 4. Reject non-finite inputs
    std::vector<float> bad_mag = mag;
    bad_mag[0] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> bad_out;
    check(!kokoro_istft_synthesize(bad_mag.data(), phase.data(), n_frames, n_fft, hop, bad_out, false),
          "iSTFT rejects NaN magnitude");

    // 5. WAV round-trip at 24kHz
    const std::vector<uint8_t> wav = kokoro_encode_wav_pcm16(recon, static_cast<uint32_t>(cfg.sample_rate));
    WavAudio decoded;
    check(decode_wav_mono_f32(wav.data(), wav.size(), decoded, static_cast<uint32_t>(cfg.sample_rate)),
          "24kHz Kokoro WAV decodes cleanly");
    check(decoded.sample_rate == 24000 && decoded.channels == 1 && decoded.bits_per_sample == 16,
          "decoded WAV metadata is 24kHz mono PCM16");
    check(decoded.samples.size() == recon.size(), "decoded WAV sample count matches PCM length");
    float wav_err = 0.0f;
    for (size_t i = 0; i < recon.size(); ++i) {
        wav_err = std::max(wav_err, std::abs(decoded.samples[i] - recon[i]));
    }
    check(wav_err < 1e-3f, "24kHz WAV round-trip matches PCM within 1e-3");
}

}  // namespace

int main() {
    test_config_defaults();
    test_phoneme_tokenizer();
    test_style_lookup();
    test_istft_and_wav_roundtrip();
    if (failures) {
        std::printf("kokoro_test: FAILED\n");
        return 1;
    }
    std::printf("kokoro_test: ALL PASSED\n");
    return 0;
}
