#pragma once
// basalt/audio/mel.hpp - 16kHz WAV/PCM reader and Whisper / Qwen3-ASR Slaney log-mel spectrogram frontend.

#include "basalt/audio/wav.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::audio {

constexpr int kWhisperSampleRate = 16000;
constexpr int kWhisperNfft = 400;
constexpr int kWhisperHopLength = 160;
constexpr int kWhisperNMels80 = 80;
constexpr int kWhisperNMels128 = 128;

struct MelConfig {
    int sample_rate = kWhisperSampleRate;
    int n_fft = kWhisperNfft;
    int hop_length = kWhisperHopLength;
    int n_mels = kWhisperNMels80;
    float f_min = 0.0f;
    float f_max = 8000.0f;
    bool center = true;
    bool drop_last_frame = true;  // Whisper drops the final frame of center-padded STFT
    bool whisper_norm = true;     // log10 clamp + (x + 4.0) / 4.0
};

struct WavAudio {
    uint32_t sample_rate = 0;
    uint16_t channels = 0;
    uint16_t bits_per_sample = 0;
    std::vector<float> samples;  // mono normalized [-1, 1] if decoded via decode_wav_mono_f32
};

struct MelSpectrogram {
    int n_mels = 0;
    int n_frames = 0;
    std::vector<float> data;  // row-major [n_mels, n_frames]
};

/// Decodes a RIFF/WAVE byte buffer (PCM16, PCM24, PCM32, or IEEE float32) into mono float samples.
/// If `target_sample_rate > 0` and differs from the WAV sample rate, linearly resamples to `target_sample_rate`.
/// Returns false on malformed or unsupported WAV data.
bool decode_wav_mono_f32(const uint8_t* wav_bytes, size_t wav_size, WavAudio& out,
                         uint32_t target_sample_rate = kWhisperSampleRate);

/// Converts raw signed 16-bit little-endian PCM bytes to normalized mono float samples in [-1, 1].
std::vector<float> pcm16_le_to_f32(const uint8_t* pcm_bytes, size_t byte_len, int channels = 1);

/// Slaney mel scale conversions (matching librosa htk=False).
float hz_to_mel_slaney(float hz);
float mel_to_hz_slaney(float mel);

/// Builds a periodic Hann window of length `n_fft`: w[n] = 0.5 * (1 - cos(2*pi*n / n_fft)).
std::vector<float> make_hann_window(int n_fft);

/// Builds a Slaney-normalized mel filterbank matrix of shape [n_mels, n_fft / 2 + 1].
std::vector<float> make_slaney_mel_filterbank(int sample_rate, int n_fft, int n_mels,
                                              float f_min = 0.0f, float f_max = 8000.0f);

/// Computes the Whisper / Qwen3-ASR log-mel spectrogram from mono float samples.
MelSpectrogram compute_mel_spectrogram(const float* samples, size_t n_samples,
                                       const MelConfig& cfg = {});

}  // namespace basalt::audio
