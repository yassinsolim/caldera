// include/basalt/diffusion/png.hpp - Minimal dependency-free RGB uint8 PNG encoder.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::diffusion {

namespace detail {

inline void append_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

inline uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

inline uint32_t adler32_calc(const uint8_t* data, size_t len) {
    constexpr uint32_t kModAdler = 65521u;
    uint32_t a = 1u;
    uint32_t b = 0u;
    for (size_t i = 0; i < len; ++i) {
        a += data[i];
        if (a >= kModAdler) a -= kModAdler;
        b += a;
        if (b >= kModAdler) b -= kModAdler;
    }
    return (b << 16) | a;
}

inline void append_png_chunk(std::vector<uint8_t>& out, const char type[4],
                             const uint8_t* payload, size_t len) {
    append_be32(out, static_cast<uint32_t>(len));
    const size_t type_offset = out.size();
    out.push_back(static_cast<uint8_t>(type[0]));
    out.push_back(static_cast<uint8_t>(type[1]));
    out.push_back(static_cast<uint8_t>(type[2]));
    out.push_back(static_cast<uint8_t>(type[3]));
    if (len > 0 && payload != nullptr) {
        out.insert(out.end(), payload, payload + len);
    }
    const uint32_t crc = crc32_update(0u, out.data() + type_offset, 4 + len);
    append_be32(out, crc);
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTable[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTable[triple & 0x3Fu] : '=');
    }
    return out;
}

}  // namespace detail

/// Encode an interleaved RGB uint8 image [height, width, 3] as an uncompressed
/// zlib-stored PNG (spec-compliant CRC32 + Adler-32).
inline std::vector<uint8_t> encode_png_rgb(const uint8_t* rgb, int width, int height) {
    if (width <= 0 || height <= 0 || rgb == nullptr) {
        throw std::invalid_argument("encode_png_rgb: invalid image dimensions or null buffer");
    }

    const size_t row_bytes = static_cast<size_t>(width) * 3u;
    const size_t raw_size = static_cast<size_t>(height) * (1u + row_bytes);

    // Build unfiltered scanlines: [filter=0, R, G, B, ...] per row.
    std::vector<uint8_t> raw(raw_size);
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * (1u + row_bytes);
        dst[0] = 0u;  // Filter type 0: None
        const uint8_t* src = rgb + static_cast<size_t>(y) * row_bytes;
        std::copy(src, src + row_bytes, dst + 1);
    }

    // Wrap raw scanlines in a zlib stream with uncompressed DEFLATE stored blocks.
    constexpr size_t kMaxBlock = 65535u;
    const size_t num_blocks = std::max<size_t>(1u, (raw_size + kMaxBlock - 1u) / kMaxBlock);
    std::vector<uint8_t> zlib_stream;
    zlib_stream.reserve(2u + raw_size + num_blocks * 5u + 4u);

    // Zlib CMF=0x78 (32K window, deflate), FLG=0x01 (FCHECK=1 so 0x7801 % 31 == 0).
    zlib_stream.push_back(0x78u);
    zlib_stream.push_back(0x01u);

    size_t pos = 0;
    while (pos < raw_size) {
        const size_t chunk_len = std::min(kMaxBlock, raw_size - pos);
        const bool is_final = (pos + chunk_len == raw_size);
        zlib_stream.push_back(is_final ? 0x01u : 0x00u);  // BFINAL + BTYPE=00 (stored)
        const uint16_t len16 = static_cast<uint16_t>(chunk_len);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib_stream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        zlib_stream.insert(zlib_stream.end(), raw.data() + pos, raw.data() + pos + chunk_len);
        pos += chunk_len;
    }

    detail::append_be32(zlib_stream, detail::adler32_calc(raw.data(), raw.size()));

    // Assemble PNG file.
    std::vector<uint8_t> png;
    png.reserve(8u + 25u + 12u + zlib_stream.size() + 12u);

    static constexpr uint8_t kSig[8] = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
    png.insert(png.end(), kSig, kSig + 8);

    // IHDR: width(4), height(4), bit_depth=8, color_type=2 (RGB), compression=0, filter=0, interlace=0
    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    detail::append_be32(ihdr, static_cast<uint32_t>(width));
    detail::append_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8u);
    ihdr.push_back(2u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    detail::append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());

    // IDAT
    detail::append_png_chunk(png, "IDAT", zlib_stream.data(), zlib_stream.size());

    // IEND
    detail::append_png_chunk(png, "IEND", nullptr, 0);

    return png;
}

/// Convenience wrapper returning base64-encoded PNG string for `/v1/images/generations`.
inline std::string encode_png_rgb_base64(const uint8_t* rgb, int width, int height) {
    const auto bytes = encode_png_rgb(rgb, width, height);
    return detail::base64_encode(bytes.data(), bytes.size());
}

}  // namespace basalt::diffusion
