// tests/audio/mel_test.cpp - unit tests for 16kHz WAV reader and Whisper/Qwen3-ASR Slaney mel frontend.
#include "basalt/audio/mel.hpp"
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
    std::printf("mel  %-64s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}

void test_mel_filterbank_shapes_and_slaney_norm() {
    const int n_freqs = kWhisperNfft / 2 + 1;  // 201
    for (int n_mels : {kWhisperNMels80, kWhisperNMels128}) {
        const auto fb = make_slaney_mel_filterbank(kWhisperSampleRate, kWhisperNfft, n_mels, 0.0f, 8000.0f);
        check(fb.size() == static_cast<size_t>(n_mels * n_freqs),
              "mel filterbank shape [" + std::to_string(n_mels) + ", 201]");

        bool all_finite_nonneg = true;
        int nonzero_rows = 0;
        for (int m = 0; m < n_mels; ++m) {
            double row_sum = 0.0;
            for (int k = 0; k < n_freqs; ++k) {
                const float v = fb[static_cast<size_t>(m) * static_cast<size_t>(n_freqs) + static_cast<size_t>(k)];
                if (!std::isfinite(v) || v < 0.0f) all_finite_nonneg = false;
                row_sum += static_cast<double>(v);
            }
            if (row_sum > 0.0) ++nonzero_rows;
        }
        check(all_finite_nonneg, std::to_string(n_mels) + "-bin filterbank is finite and non-negative");
        check(nonzero_rows == n_mels, std::to_string(n_mels) + "-bin filterbank has all active bands");
    }
}

void test_sine_peak_localization() {
    constexpr double kTwoPi = 6.28318530717958647692;
    const int sr = kWhisperSampleRate;
    const size_t n_samples = static_cast<size_t>(sr);  // 1.0 second = 100 frames

    auto test_freq = [&](double freq_hz, int n_mels) {
        std::vector<float> audio(n_samples);
        for (size_t i = 0; i < n_samples; ++i) {
            audio[i] = static_cast<float>(0.5 * std::sin(kTwoPi * freq_hz * static_cast<double>(i) / sr));
        }
        MelConfig cfg;
        cfg.n_mels = n_mels;
        const MelSpectrogram mel = compute_mel_spectrogram(audio.data(), audio.size(), cfg);
        check(mel.n_mels == n_mels && mel.n_frames == 100,
              "1s audio yields [n_mels=" + std::to_string(n_mels) + ", 100] frames");

        // Find mel bin with highest energy at middle frame t = 50
        int best_bin = 0;
        float best_val = -1e30f;
        for (int m = 0; m < mel.n_mels; ++m) {
            const float v = mel.data[static_cast<size_t>(m) * static_cast<size_t>(mel.n_frames) + 50];
            if (v > best_val) {
                best_val = v;
                best_bin = m;
            }
        }

        const float mel_min = hz_to_mel_slaney(0.0f);
        const float mel_max = hz_to_mel_slaney(8000.0f);
        const float target_mel = hz_to_mel_slaney(static_cast<float>(freq_hz));
        const int expected_bin = static_cast<int>(std::llround(
            (target_mel - mel_min) / (mel_max - mel_min) * static_cast<double>(n_mels + 1))) - 1;

        check(std::abs(best_bin - expected_bin) <= 1,
              "sine " + std::to_string(static_cast<int>(freq_hz)) + "Hz peak bin (" +
                  std::to_string(best_bin) + " vs expected " + std::to_string(expected_bin) + ")");
    };

    test_freq(1000.0, kWhisperNMels80);
    test_freq(4000.0, kWhisperNMels128);
}

void test_wav_roundtrip() {
    constexpr double kTwoPi = 6.28318530717958647692;
    const size_t n = 3200;  // 0.2s at 16kHz
    std::vector<float> src(n);
    for (size_t i = 0; i < n; ++i) {
        src[i] = static_cast<float>(0.6 * std::sin(kTwoPi * 440.0 * static_cast<double>(i) / 16000.0));
    }

    // PCM16 round-trip
    const auto wav16 = encode_wav_pcm16(src.data(), src.size(), 16000, 1);
    WavAudio dec16;
    check(decode_wav_mono_f32(wav16.data(), wav16.size(), dec16, 16000), "decode_wav_mono_f32 PCM16 succeeds");
    check(dec16.sample_rate == 16000 && dec16.samples.size() == n, "PCM16 decoded shape matches");
    float max_err16 = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err16 = std::max(max_err16, std::abs(dec16.samples[i] - src[i]));
    }
    check(max_err16 < 1e-4f, "PCM16 round-trip error < 1e-4");

    // Float32 round-trip
    const auto wav32 = encode_wav_f32(src.data(), src.size(), 16000, 1);
    WavAudio dec32;
    check(decode_wav_mono_f32(wav32.data(), wav32.size(), dec32, 16000), "decode_wav_mono_f32 IEEE-f32 succeeds");
    float max_err32 = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err32 = std::max(max_err32, std::abs(dec32.samples[i] - src[i]));
    }
    check(max_err32 < 1e-6f, "IEEE-f32 round-trip error < 1e-6");
}

void test_whisper_norm_bounds() {
    std::vector<float> silence(16000, 0.0f);
    MelConfig cfg;
    cfg.n_mels = kWhisperNMels80;
    const auto mel_sil = compute_mel_spectrogram(silence.data(), silence.size(), cfg);
    bool sil_ok = !mel_sil.data.empty();
    for (float v : mel_sil.data) {
        // log10(1e-10) = -10.0 => (-10.0 + 4.0) / 4.0 = -1.5
        if (!std::isfinite(v) || std::abs(v - (-1.5f)) > 1e-4f) sil_ok = false;
    }
    check(sil_ok, "silence normalizes to -1.5 under Whisper log-mel");

    std::vector<float> impulse(16000, 0.0f);
    impulse[8000] = 1.0f;
    const auto mel_imp = compute_mel_spectrogram(impulse.data(), impulse.size(), cfg);
    const auto [mn, mx] = std::minmax_element(mel_imp.data.begin(), mel_imp.data.end());
    const float span = *mx - *mn;
    check(std::isfinite(*mn) && std::isfinite(*mx) && span <= 2.0001f,
          "Whisper dynamic range clamping keeps normalized span <= 2.0");
}

}  // namespace

int main() {
    test_mel_filterbank_shapes_and_slaney_norm();
    test_sine_peak_localization();
    test_wav_roundtrip();
    test_whisper_norm_bounds();
    return failures ? 1 : 0;
}
