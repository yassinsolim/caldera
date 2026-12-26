// src/audio/mel.cpp - 16kHz WAV/PCM reader and Whisper / Qwen3-ASR Slaney log-mel spectrogram frontend.
#include "basalt/audio/mel.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <stdexcept>

namespace basalt::audio {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

uint16_t get_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t get_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

int16_t get_i16_le(const uint8_t* p) {
    const uint16_t u = get_u16_le(p);
    int16_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

int32_t get_i32_le(const uint8_t* p) {
    const uint32_t u = get_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

float get_f32_le(const uint8_t* p) {
    const uint32_t u = get_u32_le(p);
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// In-place radix-2 Cooley-Tukey complex FFT. `n` must be a power of 2.
void fft_radix2(std::vector<std::complex<double>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }

    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * kTwoPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            const size_t half = len >> 1;
            for (size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) {
            x *= inv_n;
        }
    }
}

// Precomputed Bluestein / radix-2 plan for arbitrary real DFT length `n_fft`.
struct RealDftPlan {
    int n_fft = 0;
    size_t m = 0;
    bool is_pow2 = false;
    std::vector<std::complex<double>> chirp;
    std::vector<std::complex<double>> b_fft;
    std::vector<std::complex<double>> buf_a;
    std::vector<std::complex<double>> buf_b;

    explicit RealDftPlan(int n) : n_fft(n) {
        is_pow2 = (n > 0) && ((n & (n - 1)) == 0);
        if (is_pow2) {
            m = static_cast<size_t>(n);
            buf_a.resize(m);
            return;
        }
        m = next_pow2(static_cast<size_t>(2 * n - 1));
        chirp.resize(static_cast<size_t>(n));
        b_fft.assign(m, std::complex<double>(0.0, 0.0));
        for (int k = 0; k < n; ++k) {
            const double angle = kPi * static_cast<double>(static_cast<int64_t>(k) * k) / static_cast<double>(n);
            chirp[static_cast<size_t>(k)] = std::complex<double>(std::cos(angle), -std::sin(angle));
            const std::complex<double> conj_c(std::cos(angle), std::sin(angle));
            b_fft[static_cast<size_t>(k)] = conj_c;
            if (k > 0) {
                b_fft[m - static_cast<size_t>(k)] = conj_c;
            }
        }
        fft_radix2(b_fft, false);
        buf_a.resize(m);
        buf_b.resize(m);
    }

    // Computes power spectrum |X[k]|^2 for k = 0..n_fft/2.
    void power_spectrum(const double* frame, double* out_power) {
        const int n_freqs = n_fft / 2 + 1;
        if (is_pow2) {
            for (int i = 0; i < n_fft; ++i) {
                buf_a[static_cast<size_t>(i)] = std::complex<double>(frame[i], 0.0);
            }
            fft_radix2(buf_a, false);
            for (int k = 0; k < n_freqs; ++k) {
                const auto& z = buf_a[static_cast<size_t>(k)];
                out_power[k] = z.real() * z.real() + z.imag() * z.imag();
            }
            return;
        }

        std::fill(buf_a.begin(), buf_a.end(), std::complex<double>(0.0, 0.0));
        for (int i = 0; i < n_fft; ++i) {
            buf_a[static_cast<size_t>(i)] = frame[i] * chirp[static_cast<size_t>(i)];
        }
        fft_radix2(buf_a, false);
        for (size_t i = 0; i < m; ++i) {
            buf_b[i] = buf_a[i] * b_fft[i];
        }
        fft_radix2(buf_b, true);
        for (int k = 0; k < n_freqs; ++k) {
            const std::complex<double> z = buf_b[static_cast<size_t>(k)] * chirp[static_cast<size_t>(k)];
            out_power[k] = z.real() * z.real() + z.imag() * z.imag();
        }
    }
};

std::vector<float> linear_resample(const std::vector<float>& in, uint32_t src_rate, uint32_t dst_rate) {
    if (in.empty() || src_rate == dst_rate || src_rate == 0 || dst_rate == 0) {
        return in;
    }
    const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
    const size_t out_len = static_cast<size_t>(std::max<int64_t>(1, std::llround(static_cast<double>(in.size()) * ratio)));
    std::vector<float> out(out_len);
    const double inv_ratio = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
    for (size_t i = 0; i < out_len; ++i) {
        const double pos = static_cast<double>(i) * inv_ratio;
        const size_t idx0 = static_cast<size_t>(pos);
        if (idx0 + 1 >= in.size()) {
            out[i] = in.back();
        } else {
            const double frac = pos - static_cast<double>(idx0);
            out[i] = static_cast<float>(in[idx0] * (1.0 - frac) + in[idx0 + 1] * frac);
        }
    }
    return out;
}

}  // namespace

bool decode_wav_mono_f32(const uint8_t* wav_bytes, size_t wav_size, WavAudio& out,
                         uint32_t target_sample_rate) {
    if (!wav_bytes || wav_size < 44) return false;
    if (std::memcmp(wav_bytes, "RIFF", 4) != 0 || std::memcmp(wav_bytes + 8, "WAVE", 4) != 0) {
        return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    uint16_t audio_format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* data_ptr = nullptr;
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= wav_size) {
        const uint8_t* chunk_id = wav_bytes + pos;
        const uint32_t chunk_size = get_u32_le(wav_bytes + pos + 4);
        const size_t payload_pos = pos + 8;
        if (payload_pos > wav_size) break;
        const size_t avail = wav_size - payload_pos;
        const size_t actual_size = std::min<size_t>(chunk_size, avail);

        if (std::memcmp(chunk_id, "fmt ", 4) == 0 && actual_size >= 16) {
            audio_format = get_u16_le(wav_bytes + payload_pos + 0);
            channels = get_u16_le(wav_bytes + payload_pos + 2);
            sample_rate = get_u32_le(wav_bytes + payload_pos + 4);
            bits_per_sample = get_u16_le(wav_bytes + payload_pos + 14);
            // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE) subformat if present
            if (audio_format == 0xFFFEu && actual_size >= 40) {
                audio_format = get_u16_le(wav_bytes + payload_pos + 24);
            }
            have_fmt = true;
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            data_ptr = wav_bytes + payload_pos;
            data_size = (chunk_size == 0xFFFFFFFFu) ? avail : actual_size;
            have_data = true;
            break;
        }

        const size_t padded = static_cast<size_t>(chunk_size) + (chunk_size & 1u);
        if (payload_pos + padded <= pos) break;
        pos = payload_pos + padded;
    }

    if (!have_fmt || !have_data || channels == 0 || sample_rate == 0) return false;
    if (audio_format != 1u && audio_format != 3u) return false;
    if (audio_format == 1u && bits_per_sample != 16 && bits_per_sample != 24 && bits_per_sample != 32) {
        return false;
    }
    if (audio_format == 3u && bits_per_sample != 32) return false;

    const size_t bytes_per_sample = bits_per_sample / 8u;
    const size_t frame_bytes = bytes_per_sample * channels;
    if (frame_bytes == 0) return false;
    const size_t n_frames = data_size / frame_bytes;

    std::vector<float> mono(n_frames);
    const float inv_ch = 1.0f / static_cast<float>(channels);

    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        const uint8_t* frame_p = data_ptr + i * frame_bytes;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* sp = frame_p + static_cast<size_t>(c) * bytes_per_sample;
            double v = 0.0;
            if (audio_format == 3u) {
                const float f = get_f32_le(sp);
                v = std::isfinite(f) ? static_cast<double>(f) : 0.0;
            } else if (bits_per_sample == 16) {
                v = static_cast<double>(get_i16_le(sp)) / 32768.0;
            } else if (bits_per_sample == 24) {
                int32_t raw = static_cast<int32_t>(sp[0]) | (static_cast<int32_t>(sp[1]) << 8) |
                              (static_cast<int32_t>(sp[2]) << 16);
                if (raw & 0x800000) raw |= ~0xFFFFFF;
                v = static_cast<double>(raw) / 8388608.0;
            } else {
                v = static_cast<double>(get_i32_le(sp)) / 2147483648.0;
            }
            sum += v;
        }
        mono[i] = static_cast<float>(sum * inv_ch);
    }

    if (target_sample_rate > 0 && sample_rate != target_sample_rate) {
        mono = linear_resample(mono, sample_rate, target_sample_rate);
        out.sample_rate = target_sample_rate;
    } else {
        out.sample_rate = sample_rate;
    }
    out.channels = 1;
    out.bits_per_sample = bits_per_sample;
    out.samples = std::move(mono);
    return true;
}

std::vector<float> pcm16_le_to_f32(const uint8_t* pcm_bytes, size_t byte_len, int channels) {
    if (!pcm_bytes || channels <= 0) return {};
    const size_t frame_bytes = static_cast<size_t>(channels) * 2u;
    const size_t n_frames = byte_len / frame_bytes;
    std::vector<float> out(n_frames);
    const double inv_ch = 1.0 / static_cast<double>(channels);
    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        for (int c = 0; c < channels; ++c) {
            sum += static_cast<double>(get_i16_le(pcm_bytes + i * frame_bytes + static_cast<size_t>(c) * 2u)) /
                   32768.0;
        }
        out[i] = static_cast<float>(sum * inv_ch);
    }
    return out;
}

float hz_to_mel_slaney(float hz) {
    constexpr double f_min = 0.0;
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = (min_log_hz - f_min) / f_sp;  // 15.0
    const double logstep = std::log(6.4) / 27.0;

    const double f = static_cast<double>(hz);
    if (f >= min_log_hz) {
        return static_cast<float>(min_log_mel + std::log(f / min_log_hz) / logstep);
    }
    return static_cast<float>((f - f_min) / f_sp);
}

float mel_to_hz_slaney(float mel) {
    constexpr double f_min = 0.0;
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = (min_log_hz - f_min) / f_sp;  // 15.0
    const double logstep = std::log(6.4) / 27.0;

    const double m = static_cast<double>(mel);
    if (m >= min_log_mel) {
        return static_cast<float>(min_log_hz * std::exp(logstep * (m - min_log_mel)));
    }
    return static_cast<float>(f_min + f_sp * m);
}

std::vector<float> make_hann_window(int n_fft) {
    if (n_fft <= 0) {
        throw std::invalid_argument("make_hann_window: n_fft must be > 0");
    }
    std::vector<float> win(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i) {
        win[static_cast<size_t>(i)] =
            static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(n_fft))));
    }
    return win;
}

std::vector<float> make_slaney_mel_filterbank(int sample_rate, int n_fft, int n_mels,
                                              float f_min, float f_max) {
    if (sample_rate <= 0 || n_fft <= 0 || n_mels <= 0) {
        throw std::invalid_argument("make_slaney_mel_filterbank: sample_rate, n_fft, n_mels must be > 0");
    }
    const int n_freqs = n_fft / 2 + 1;
    std::vector<float> fb(static_cast<size_t>(n_mels) * static_cast<size_t>(n_freqs), 0.0f);

    std::vector<double> fftfreqs(static_cast<size_t>(n_freqs));
    for (int k = 0; k < n_freqs; ++k) {
        fftfreqs[static_cast<size_t>(k)] =
            static_cast<double>(k) * static_cast<double>(sample_rate) / static_cast<double>(n_fft);
    }

    const double mel_min = static_cast<double>(hz_to_mel_slaney(f_min));
    const double mel_max = static_cast<double>(hz_to_mel_slaney(f_max));
    std::vector<double> mel_f(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        const double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        mel_f[static_cast<size_t>(i)] = static_cast<double>(mel_to_hz_slaney(static_cast<float>(m)));
    }

    for (int i = 0; i < n_mels; ++i) {
        const double f_left = mel_f[static_cast<size_t>(i)];
        const double f_center = mel_f[static_cast<size_t>(i + 1)];
        const double f_right = mel_f[static_cast<size_t>(i + 2)];
        const double f_diff_l = f_center - f_left;
        const double f_diff_r = f_right - f_center;
        const double enorm = (f_right > f_left) ? (2.0 / (f_right - f_left)) : 0.0;

        for (int k = 0; k < n_freqs; ++k) {
            const double f = fftfreqs[static_cast<size_t>(k)];
            const double lower = (f_diff_l > 0.0) ? ((f - f_left) / f_diff_l) : 0.0;
            const double upper = (f_diff_r > 0.0) ? ((f_right - f) / f_diff_r) : 0.0;
            const double w = std::max(0.0, std::min(lower, upper)) * enorm;
            fb[static_cast<size_t>(i) * static_cast<size_t>(n_freqs) + static_cast<size_t>(k)] =
                static_cast<float>(w);
        }
    }
    return fb;
}

MelSpectrogram compute_mel_spectrogram(const float* samples, size_t n_samples, const MelConfig& cfg) {
    if (cfg.n_fft <= 0 || cfg.hop_length <= 0 || cfg.n_mels <= 0 || cfg.sample_rate <= 0) {
        throw std::invalid_argument("compute_mel_spectrogram: invalid MelConfig");
    }

    const int n_fft = cfg.n_fft;
    const int hop = cfg.hop_length;
    const int n_freqs = n_fft / 2 + 1;
    const int pad = cfg.center ? (n_fft / 2) : 0;

    std::vector<float> padded;
    if (n_samples == 0) {
        padded.assign(static_cast<size_t>(n_fft), 0.0f);
    } else if (cfg.center) {
        padded.resize(n_samples + static_cast<size_t>(2 * pad));
        for (int i = 0; i < pad; ++i) {
            // Reflect padding (matches torch.stft(..., center=True, pad_mode="reflect"))
            const size_t src = (n_samples > 1)
                                   ? static_cast<size_t>(std::min<int64_t>(pad - i, static_cast<int64_t>(n_samples) - 1))
                                   : 0;
            padded[static_cast<size_t>(i)] = samples[src];
        }
        std::memcpy(padded.data() + pad, samples, n_samples * sizeof(float));
        for (int i = 0; i < pad; ++i) {
            const size_t src = (n_samples > 1)
                                   ? (n_samples - 1 - static_cast<size_t>(std::min<int64_t>(i + 1, static_cast<int64_t>(n_samples) - 1)))
                                   : 0;
            padded[static_cast<size_t>(pad) + n_samples + static_cast<size_t>(i)] = samples[src];
        }
    } else {
        padded.assign(samples, samples + n_samples);
    }

    if (padded.size() < static_cast<size_t>(n_fft)) {
        padded.resize(static_cast<size_t>(n_fft), 0.0f);
    }

    int total_frames = static_cast<int>((padded.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop) + 1);
    if (cfg.center && cfg.drop_last_frame && total_frames > 1) {
        total_frames -= 1;
    }

    const std::vector<float> window = make_hann_window(n_fft);
    const std::vector<float> fb = make_slaney_mel_filterbank(cfg.sample_rate, n_fft, cfg.n_mels, cfg.f_min, cfg.f_max);

    RealDftPlan plan(n_fft);
    std::vector<double> frame_buf(static_cast<size_t>(n_fft));
    std::vector<double> power_buf(static_cast<size_t>(n_freqs));

    MelSpectrogram out;
    out.n_mels = cfg.n_mels;
    out.n_frames = total_frames;
    out.data.resize(static_cast<size_t>(cfg.n_mels) * static_cast<size_t>(total_frames));

    float max_log = -1e30f;
    for (int t = 0; t < total_frames; ++t) {
        const size_t start = static_cast<size_t>(t) * static_cast<size_t>(hop);
        for (int i = 0; i < n_fft; ++i) {
            frame_buf[static_cast<size_t>(i)] =
                static_cast<double>(padded[start + static_cast<size_t>(i)]) *
                static_cast<double>(window[static_cast<size_t>(i)]);
        }
        plan.power_spectrum(frame_buf.data(), power_buf.data());

        for (int m = 0; m < cfg.n_mels; ++m) {
            const float* fb_row = fb.data() + static_cast<size_t>(m) * static_cast<size_t>(n_freqs);
            double acc = 0.0;
            for (int k = 0; k < n_freqs; ++k) {
                acc += static_cast<double>(fb_row[k]) * power_buf[static_cast<size_t>(k)];
            }
            float val = static_cast<float>(acc);
            if (cfg.whisper_norm) {
                val = std::log10(std::max(val, 1e-10f));
                if (val > max_log) max_log = val;
            }
            out.data[static_cast<size_t>(m) * static_cast<size_t>(total_frames) + static_cast<size_t>(t)] = val;
        }
    }

    if (cfg.whisper_norm) {
        const float floor_val = max_log - 8.0f;
        for (float& v : out.data) {
            v = (std::max(v, floor_val) + 4.0f) / 4.0f;
        }
    }

    return out;
}

}  // namespace basalt::audio
