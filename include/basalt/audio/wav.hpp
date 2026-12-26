#pragma once
// basalt/audio/wav.hpp - PCM16 / IEEE-float32 WAV header and chunked streaming encoder.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::audio {

namespace detail {

inline void put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

inline void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

}  // namespace detail

/// Writes a 44-byte RIFF/WAVE header in little-endian order.
/// Pass `data_bytes == 0xFFFFFFFFu` for an unbounded streaming WAV header.
inline void write_wav_header(uint8_t out[44], uint32_t sample_rate, uint16_t channels = 1,
                             uint16_t bits_per_sample = 16, uint32_t data_bytes = 0,
                             bool is_float = false) {
    const uint16_t format_tag = is_float ? 3u : 1u;
    const uint16_t block_align = static_cast<uint16_t>(channels * (bits_per_sample / 8u));
    const uint32_t byte_rate = sample_rate * static_cast<uint32_t>(block_align);
    const uint32_t riff_size = (data_bytes == 0xFFFFFFFFu)
                                   ? 0xFFFFFFFFu
                                   : (data_bytes > 0xFFFFFFFFu - 36u ? 0xFFFFFFFFu : 36u + data_bytes);

    std::memcpy(out + 0, "RIFF", 4);
    detail::put_u32_le(out + 4, riff_size);
    std::memcpy(out + 8, "WAVE", 4);
    std::memcpy(out + 12, "fmt ", 4);
    detail::put_u32_le(out + 16, 16u);
    detail::put_u16_le(out + 20, format_tag);
    detail::put_u16_le(out + 22, channels);
    detail::put_u32_le(out + 24, sample_rate);
    detail::put_u32_le(out + 28, byte_rate);
    detail::put_u16_le(out + 32, block_align);
    detail::put_u16_le(out + 34, bits_per_sample);
    std::memcpy(out + 36, "data", 4);
    detail::put_u32_le(out + 40, data_bytes);
}

inline std::vector<uint8_t> make_wav_header(uint32_t sample_rate = 24000, uint16_t channels = 1,
                                            uint16_t bits_per_sample = 16, uint32_t data_bytes = 0,
                                            bool is_float = false) {
    std::vector<uint8_t> hdr(44);
    write_wav_header(hdr.data(), sample_rate, channels, bits_per_sample, data_bytes, is_float);
    return hdr;
}

/// Converts normalized float samples in [-1, 1] to signed 16-bit PCM.
inline void float_to_pcm16(const float* samples, size_t count, int16_t* out) {
    for (size_t i = 0; i < count; ++i) {
        const float s = samples[i];
        const float clamped = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
        const long v = std::lrintf(clamped * 32767.0f);
        out[i] = static_cast<int16_t>(std::clamp<long>(v, -32768L, 32767L));
    }
}

/// Appends little-endian PCM16 bytes for `samples[0..count)` to `out`.
inline void encode_pcm16_bytes(const float* samples, size_t count, std::vector<uint8_t>& out) {
    const size_t base = out.size();
    out.resize(base + count * 2);
    for (size_t i = 0; i < count; ++i) {
        const float s = samples[i];
        const float clamped = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
        const long v = std::lrintf(clamped * 32767.0f);
        const int16_t pcm = static_cast<int16_t>(std::clamp<long>(v, -32768L, 32767L));
        detail::put_u16_le(out.data() + base + i * 2, static_cast<uint16_t>(pcm));
    }
}

/// Encodes normalized float samples as a complete 16-bit PCM WAV file in memory.
inline std::vector<uint8_t> encode_wav_pcm16(const float* samples, size_t count,
                                             uint32_t sample_rate = 24000, uint16_t channels = 1) {
    const uint32_t data_bytes = static_cast<uint32_t>(count * sizeof(int16_t));
    std::vector<uint8_t> wav(44);
    write_wav_header(wav.data(), sample_rate, channels, 16, data_bytes, false);
    encode_pcm16_bytes(samples, count, wav);
    return wav;
}

/// Encodes normalized float samples as a complete IEEE float32 WAV file in memory.
inline std::vector<uint8_t> encode_wav_f32(const float* samples, size_t count,
                                           uint32_t sample_rate = 24000, uint16_t channels = 1) {
    const uint32_t data_bytes = static_cast<uint32_t>(count * sizeof(float));
    std::vector<uint8_t> wav(44 + data_bytes);
    write_wav_header(wav.data(), sample_rate, channels, 32, data_bytes, true);
    for (size_t i = 0; i < count; ++i) {
        const float s = std::isfinite(samples[i]) ? samples[i] : 0.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &s, sizeof(bits));
        detail::put_u32_le(wav.data() + 44 + i * 4, bits);
    }
    return wav;
}

}  // namespace basalt::audio
