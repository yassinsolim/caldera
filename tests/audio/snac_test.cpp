// tests/audio/snac_test.cpp - unit tests for SNAC 24kHz audio decoder, Orpheus parser, and WAV encoder.
#include "basalt/audio/snac.hpp"
#include "basalt/audio/wav.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::audio;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("snac %-64s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}

bool near(float a, float b, float eps = 1e-5f) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void test_orpheus_parser() {
    const int32_t ids[7] = {
        kOrpheusAudioTokenBase + 4096 * 0 + 17,
        kOrpheusAudioTokenBase + 4096 * 1 + 100,
        kOrpheusAudioTokenBase + 4096 * 2 + 201,
        kOrpheusAudioTokenBase + 4096 * 3 + 202,
        kOrpheusAudioTokenBase + 4096 * 4 + 101,
        kOrpheusAudioTokenBase + 4096 * 5 + 203,
        kOrpheusAudioTokenBase + 4096 * 6 + 4095,
    };
    OrpheusFrame fr;
    check(parse_orpheus_frame(ids, fr), "parse_orpheus_frame accepts valid 7-token frame");
    check(fr.level0 == 17 && fr.level1[0] == 100 && fr.level1[1] == 101 &&
              fr.level2[0] == 201 && fr.level2[1] == 202 && fr.level2[2] == 203 && fr.level2[3] == 4095,
          "parse_orpheus_frame extracts 1+2+4 codes in hierarchical order");

    int32_t bad[7];
    std::memcpy(bad, ids, sizeof(bad));
    bad[3] = kOrpheusAudioTokenBase + 4096 * 3 + 4096;  // out of range
    check(!parse_orpheus_frame(bad, fr), "parse_orpheus_frame rejects out-of-range code");

    bad[3] = kOrpheusAudioTokenBase + 4096 * 3 - 1;
    check(!parse_orpheus_frame(bad, fr), "parse_orpheus_frame rejects negative offset code");

    std::vector<int32_t> stream = {128264};  // start-of-audio control token
    stream.insert(stream.end(), std::begin(ids), std::end(ids));
    stream.push_back(128265);  // end-of-audio
    std::vector<OrpheusFrame> frames;
    const size_t n = parse_orpheus_tokens(stream.data(), stream.size(), frames);
    check(n == 1 && frames.size() == 1 && frames[0].level0 == 17,
          "parse_orpheus_tokens skips control tokens and extracts 1 frame");
}

void test_ops_against_reference() {
    // 1. Snake1D
    {
        const int C = 3, L = 5;
        const float x[C * L] = {
            0.0f, 0.5f, -0.5f, 1.2f, -1.2f,
            0.3f, -0.7f, 2.1f, -0.1f, 0.8f,
            1.0f, -1.0f, 0.2f, -0.2f, 0.4f,
        };
        const float alpha[C] = {1.5f, 0.0f, 0.25f};
        float y[C * L] = {};
        snac_ops::snake1d(x, alpha, y, C, L);
        bool ok = true;
        for (int c = 0; c < C; ++c) {
            for (int t = 0; t < L; ++t) {
                const float xv = x[c * L + t];
                const float ref = (alpha[c] == 0.0f) ? xv : xv + std::pow(std::sin(alpha[c] * xv), 2.0f) / alpha[c];
                ok &= near(y[c * L + t], ref);
            }
        }
        check(ok, "snake1d matches reference including alpha=0");
    }

    // 2. Conv1D with dilation=2 and groups=2
    {
        const int in_ch = 4, out_ch = 4, len = 6, kernel = 3, dil = 2, groups = 2;
        const int pad = (kernel - 1) * dil / 2;  // 2
        std::vector<float> x(in_ch * len);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.3f);
        std::vector<float> w(out_ch * (in_ch / groups) * kernel);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.2f);
        const float bias[out_ch] = {0.1f, -0.2f, 0.3f, -0.4f};
        std::vector<float> y(out_ch * len, 0.0f);
        snac_ops::conv1d(x.data(), in_ch, len, w.data(), bias, out_ch, kernel, 1, pad, pad, dil, groups, y.data());

        bool ok = true;
        const int in_pg = in_ch / groups;
        const int out_pg = out_ch / groups;
        for (int oc = 0; oc < out_ch; ++oc) {
            const int g = oc / out_pg;
            for (int t = 0; t < len; ++t) {
                float ref = bias[oc];
                for (int ic = 0; ic < in_pg; ++ic) {
                    for (int k = 0; k < kernel; ++k) {
                        const int idx = t - pad + k * dil;
                        if (idx >= 0 && idx < len) {
                            ref += x[(g * in_pg + ic) * len + idx] * w[(oc * in_pg + ic) * kernel + k];
                        }
                    }
                }
                ok &= near(y[oc * len + t], ref);
            }
        }
        check(ok, "conv1d with dilation=2 and groups=2 matches naive reference");
    }

    // 3. ConvTranspose1D with stride=4, kernel=8, padding=2
    {
        const int in_ch = 2, out_ch = 3, len = 4, stride = 4, kernel = 8, padding = 2;
        const int out_len = (len - 1) * stride - 2 * padding + kernel;  // 16
        std::vector<float> x(in_ch * len);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i + 1) * 0.25f;
        std::vector<float> w(in_ch * out_ch * kernel);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(static_cast<float>(i) * 0.17f);
        const float bias[out_ch] = {0.05f, -0.1f, 0.2f};
        std::vector<float> y(out_ch * out_len, 0.0f);
        snac_ops::conv_transpose1d(x.data(), in_ch, len, w.data(), bias, out_ch, kernel, stride, padding, y.data());

        std::vector<float> ref(out_ch * out_len, 0.0f);
        for (int oc = 0; oc < out_ch; ++oc) {
            for (int t = 0; t < out_len; ++t) ref[oc * out_len + t] = bias[oc];
        }
        for (int ic = 0; ic < in_ch; ++ic) {
            for (int t = 0; t < len; ++t) {
                for (int oc = 0; oc < out_ch; ++oc) {
                    for (int k = 0; k < kernel; ++k) {
                        const int to = t * stride - padding + k;
                        if (to >= 0 && to < out_len) {
                            ref[oc * out_len + to] += x[ic * len + t] * w[(ic * out_ch + oc) * kernel + k];
                        }
                    }
                }
            }
        }
        bool ok = out_len == len * stride;
        for (size_t i = 0; i < ref.size(); ++i) ok &= near(y[i], ref[i]);
        check(ok, "conv_transpose1d stride=4 kernel=8 padding=2 matches naive reference");
    }
}

void test_wav_round_trip() {
    const float samples[5] = {-1.5f, -0.5f, 0.0f, 0.5f, std::numeric_limits<float>::quiet_NaN()};
    const std::vector<uint8_t> wav = encode_wav_pcm16(samples, 5, 24000, 1);
    check(wav.size() == 44 + 10, "encode_wav_pcm16 produces 44-byte header + 10 bytes payload");
    check(std::memcmp(wav.data(), "RIFF", 4) == 0 && std::memcmp(wav.data() + 8, "WAVE", 4) == 0 &&
              std::memcmp(wav.data() + 12, "fmt ", 4) == 0 && std::memcmp(wav.data() + 36, "data", 4) == 0,
          "WAV header has RIFF/WAVE/fmt/data tags");
    check(read_u32_le(wav.data() + 4) == 36 + 10, "WAV RIFF chunk size is 36 + data_bytes");
    check(read_u16_le(wav.data() + 20) == 1 && read_u16_le(wav.data() + 22) == 1 &&
              read_u32_le(wav.data() + 24) == 24000 && read_u32_le(wav.data() + 28) == 48000 &&
              read_u16_le(wav.data() + 32) == 2 && read_u16_le(wav.data() + 34) == 16 &&
              read_u32_le(wav.data() + 40) == 10,
          "WAV fmt/data fields match 24kHz mono PCM16");

    const auto s0 = static_cast<int16_t>(read_u16_le(wav.data() + 44));
    const auto s1 = static_cast<int16_t>(read_u16_le(wav.data() + 46));
    const auto s2 = static_cast<int16_t>(read_u16_le(wav.data() + 48));
    const auto s3 = static_cast<int16_t>(read_u16_le(wav.data() + 50));
    const auto s4 = static_cast<int16_t>(read_u16_le(wav.data() + 52));
    check(s0 == -32767 && std::abs(s1 + 16384) <= 1 && s2 == 0 && std::abs(s3 - 16384) <= 1 && s4 == 0,
          "PCM16 clamps [-1.5, NaN] and scales normalized samples");
}

void test_synthetic_snac_forward() {
    SnacDecoder dec;
    SnacConfig cfg;  // full 24kHz config: latent_dim=768, decoder_dim=1024, rates={8,8,4,2}
    dec.init_synthetic(cfg, 0.005f);
    check(dec.loaded() && cfg.samples_per_frame() == 2048, "SNAC 24kHz config has 2048 samples/frame");

    const int32_t ids[7] = {
        kOrpheusAudioTokenBase + 4096 * 0 + 42,
        kOrpheusAudioTokenBase + 4096 * 1 + 10,
        kOrpheusAudioTokenBase + 4096 * 2 + 20,
        kOrpheusAudioTokenBase + 4096 * 3 + 30,
        kOrpheusAudioTokenBase + 4096 * 4 + 40,
        kOrpheusAudioTokenBase + 4096 * 5 + 50,
        kOrpheusAudioTokenBase + 4096 * 6 + 60,
    };
    std::vector<float> pcm;
    std::string err;
    const bool ok = dec.decode_tokens(ids, 7, pcm, err);
    check(ok, "synthetic 1-frame SNAC forward pass succeeds");
    check(pcm.size() == 2048, "1-frame SNAC output has 2048 samples");
    bool bounded = !pcm.empty();
    float energy = 0.0f;
    for (float s : pcm) {
        if (!std::isfinite(s) || s < -1.0f || s > 1.0f) bounded = false;
        energy += s * s;
    }
    check(bounded && energy > 0.0f, "SNAC output samples are finite, in [-1, 1], and non-zero");
}

void test_gguf_audio_codec_loader() {
    // Build a minimal GGUF v3 file with small SNAC weights in the temp directory and load via FileRange.
    const std::string path = (std::filesystem::temp_directory_path() / "snac_test_codec.gguf").string();
    std::vector<uint8_t> buf;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_str = [&](const std::string& s) {
        push_u64(s.size());
        push_bytes(s.data(), s.size());
    };
    auto push_kv_str = [&](const std::string& k, const std::string& v) {
        push_str(k);
        push_u32(8);
        push_str(v);
    };
    auto push_kv_i32 = [&](const std::string& k, int32_t v) {
        push_str(k);
        push_u32(5);
        push_bytes(&v, 4);
    };
    auto push_kv_arr_i32 = [&](const std::string& k, const std::vector<int32_t>& arr) {
        push_str(k);
        push_u32(9);
        push_u32(5);
        push_u64(arr.size());
        for (int32_t v : arr) push_bytes(&v, 4);
    };

    struct TDesc {
        std::string name;
        std::vector<int64_t> ne;
        uint64_t off = 0;
        std::vector<float> data;
    };
    std::vector<TDesc> tensors;
    auto add_t = [&](const std::string& name, std::vector<int64_t> ne, float val) {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        tensors.push_back({name, std::move(ne), 0, std::vector<float>(static_cast<size_t>(n), val)});
    };

    // Small config: codebook_size=8, latent_dim=4, decoder_dim=8, rates={2}, dilations={1}
    for (int i = 0; i < 3; ++i) add_t("snac.codebook." + std::to_string(i) + ".weight", {4, 8}, 0.02f);
    add_t("snac.in_conv.weight", {7, 4, 8}, 0.01f);
    add_t("snac.in_conv.bias", {8}, 0.0f);
    add_t("snac.block.0.snake.alpha", {8}, 1.0f);
    add_t("snac.block.0.up.weight", {4, 4, 8}, 0.01f);
    add_t("snac.block.0.up.bias", {4}, 0.0f);
    add_t("snac.block.0.res.0.snake1.alpha", {4}, 1.0f);
    add_t("snac.block.0.res.0.conv1.weight", {7, 4, 4}, 0.01f);
    add_t("snac.block.0.res.0.conv1.bias", {4}, 0.0f);
    add_t("snac.block.0.res.0.snake2.alpha", {4}, 1.0f);
    add_t("snac.block.0.res.0.conv2.weight", {1, 4, 4}, 0.01f);
    add_t("snac.block.0.res.0.conv2.bias", {4}, 0.0f);
    add_t("snac.out_snake.alpha", {4}, 1.0f);
    add_t("snac.out_conv.weight", {7, 4, 1}, 0.01f);
    add_t("snac.out_conv.bias", {1}, 0.0f);

    push_u32(0x46554747u);  // GGUF
    push_u32(3);
    push_u64(tensors.size());
    push_u64(7);  // n_kv
    push_kv_str("general.architecture", "snac");
    push_kv_i32("snac.sample_rate", 24000);
    push_kv_i32("snac.codebook_size", 8);
    push_kv_i32("snac.latent_dim", 4);
    push_kv_i32("snac.decoder_dim", 8);
    push_kv_arr_i32("snac.rates", {2});
    push_kv_arr_i32("snac.dilations", {1});

    uint64_t cur_off = 0;
    for (auto& t : tensors) {
        t.off = cur_off;
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(0);  // F32
        push_u64(t.off);
        cur_off += t.data.size() * sizeof(float);
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    for (const auto& t : tensors) {
        push_bytes(t.data.data(), t.data.size() * sizeof(float));
    }

    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    SnacDecoder dec;
    std::string err;
    const bool opened = dec.open(basalt::core::FileRange(path), err);
    std::remove(path.c_str());
    check(opened, "SnacDecoder::open loads GGUF audio/codec from FileRange");

    std::vector<float> pcm;
    const std::vector<OrpheusFrame> frames = {{1, {2, 3}, {4, 5, 6, 7}}};
    check(dec.decode_frames(frames, pcm, err) && pcm.size() == 8,
          "loaded GGUF SnacDecoder decodes 1 frame to 4*2=8 samples");
}

}  // namespace

int main() {
    test_orpheus_parser();
    test_ops_against_reference();
    test_wav_round_trip();
    test_synthetic_snac_forward();
    test_gguf_audio_codec_loader();
    std::printf("snac_test: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
