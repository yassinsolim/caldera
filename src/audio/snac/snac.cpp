// src/audio/snac/snac.cpp - SNAC 24kHz neural audio decoder and Orpheus-3B token parser.
#include "basalt/audio/snac.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>

namespace basalt::audio {

namespace {

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T>
    T get() {
        T v{};
        if (static_cast<size_t>(end - p) < sizeof(T)) {
            ok = false;
            return v;
        }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || static_cast<uint64_t>(end - p) < n) {
            ok = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

struct Value {
    bool num = false;
    double d = 0;
    std::vector<double> arr;
};

Value read_value(Cursor& c, uint32_t t, int depth = 0) {
    Value v;
    if (depth >= 8) { c.ok = false; return v; }
    if (t == 8) { c.str(); return v; }
    if (t == 9) {
        const uint32_t et = c.get<uint32_t>();
        const uint64_t n = c.get<uint64_t>();
        if (!c.ok) return v;
        const uint64_t rem = static_cast<uint64_t>(c.end - c.p);
        if (et == 8) {
            if (n > rem / 8) { c.ok = false; return v; }
        } else if (et == 9) {
            if (n > rem / 12) { c.ok = false; return v; }
        } else {
            const size_t esz = scalar_size(et);
            if (esz == 0 || n > rem / esz) { c.ok = false; return v; }
            if (n > 4096) { c.p += static_cast<size_t>(n * esz); return v; }
        }
        if (et != 8 && et != 9) v.arr.reserve(static_cast<size_t>(n));
        for (uint64_t i = 0; c.ok && i < n; ++i) {
            const Value e = read_value(c, et, depth + 1);
            if (e.num && n <= 4096) v.arr.push_back(e.d);
        }
        return v;
    }
    v.num = true;
    switch (t) {
        case 0: v.d = c.get<uint8_t>(); break;
        case 1: v.d = c.get<int8_t>(); break;
        case 2: v.d = c.get<uint16_t>(); break;
        case 3: v.d = c.get<int16_t>(); break;
        case 4: v.d = c.get<uint32_t>(); break;
        case 5: v.d = c.get<int32_t>(); break;
        case 6: v.d = c.get<float>(); break;
        case 7: v.d = c.get<uint8_t>(); break;
        case 10: v.d = static_cast<double>(c.get<uint64_t>()); break;
        case 11: v.d = static_cast<double>(c.get<int64_t>()); break;
        case 12: v.d = c.get<double>(); break;
        default: c.ok = false;
    }
    return v;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct TensorRef {
    std::string name;
    uint32_t type = 0;
    std::vector<int64_t> ne;
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        return n;
    }
};

bool tensor_to_f32(const TensorRef& t, std::vector<float>& out, std::string& err) {
    const int64_t n = t.elems();
    if (n <= 0) {
        err = "tensor " + t.name + " is empty";
        return false;
    }
    out.resize(static_cast<size_t>(n));
    if (t.type == 0) {
        std::memcpy(out.data(), t.data, static_cast<size_t>(n) * sizeof(float));
        return true;
    }
    if (t.type == 1) {
        const auto* src = static_cast<const uint16_t*>(t.data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = fp16_to_f32(src[i]);
        return true;
    }
    if (t.type == 30) {
        const auto* src = static_cast<const uint16_t*>(t.data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
        return true;
    }
    err = "tensor " + t.name + " has unsupported type " + std::to_string(t.type);
    return false;
}

void run_conv1d(const float* x, int len, const Conv1DWeights& w, int dilation, bool causal,
                std::vector<float>& y) {
    const int pad_total = (w.kernel - 1) * dilation;
    const int pad_left = causal ? pad_total : pad_total / 2;
    const int pad_right = causal ? 0 : pad_total - pad_left;
    y.resize(static_cast<size_t>(w.out_ch) * len);
    snac_ops::conv1d(x, w.in_ch, len, w.weight.data(),
                     w.bias.empty() ? nullptr : w.bias.data(),
                     w.out_ch, w.kernel, 1, pad_left, pad_right, dilation, w.groups, y.data());
}

}  // namespace

bool parse_orpheus_frame(const int32_t token_ids[7], OrpheusFrame& out) {
    int32_t codes[7];
    for (int k = 0; k < 7; ++k) {
        const int32_t c = token_ids[k] - (kOrpheusAudioTokenBase + kSnacCodebookSize * k);
        if (c < 0 || c >= kSnacCodebookSize) return false;
        codes[k] = c;
    }
    out.level0 = codes[0];
    out.level1[0] = codes[1];
    out.level2[0] = codes[2];
    out.level2[1] = codes[3];
    out.level1[1] = codes[4];
    out.level2[2] = codes[5];
    out.level2[3] = codes[6];
    return true;
}

size_t parse_orpheus_tokens(const int32_t* tokens, size_t n_tokens, std::vector<OrpheusFrame>& frames) {
    if (!tokens || n_tokens < 7) return 0;
    size_t added = 0;
    size_t i = 0;
    while (i + 7 <= n_tokens) {
        if (tokens[i] < kOrpheusAudioTokenBase ||
            tokens[i] >= kOrpheusAudioTokenBase + kSnacCodebookSize) {
            ++i;
            continue;
        }
        OrpheusFrame f;
        if (parse_orpheus_frame(tokens + i, f)) {
            frames.push_back(f);
            ++added;
            i += 7;
        } else {
            ++i;
        }
    }
    return added;
}

namespace snac_ops {

void snake1d(const float* x, const float* alpha, float* y, int channels, int length) {
    for (int c = 0; c < channels; ++c) {
        const float a = alpha[c];
        const float* xc = x + static_cast<size_t>(c) * length;
        float* yc = y + static_cast<size_t>(c) * length;
        if (std::abs(a) < 1e-12f) {
            std::memcpy(yc, xc, static_cast<size_t>(length) * sizeof(float));
            continue;
        }
        const float inv_a = 1.0f / a;
        for (int t = 0; t < length; ++t) {
            const float s = std::sin(a * xc[t]);
            yc[t] = xc[t] + (s * s) * inv_a;
        }
    }
}

void conv1d(const float* x, int in_ch, int len, const float* weight, const float* bias,
            int out_ch, int kernel, int stride, int pad_left, int pad_right,
            int dilation, int groups, float* y) {
    const int in_per_group = in_ch / groups;
    const int out_per_group = out_ch / groups;
    const int out_len = (len + pad_left + pad_right - dilation * (kernel - 1) - 1) / stride + 1;
    if (out_len <= 0) return;

    for (int oc = 0; oc < out_ch; ++oc) {
        const int g = oc / out_per_group;
        const int ic_base = g * in_per_group;
        const float b = bias ? bias[oc] : 0.0f;
        const float* w_oc = weight + static_cast<size_t>(oc) * in_per_group * kernel;
        float* y_oc = y + static_cast<size_t>(oc) * out_len;
        for (int t = 0; t < out_len; ++t) {
            const int t_base = t * stride - pad_left;
            float acc = b;
            for (int ic = 0; ic < in_per_group; ++ic) {
                const float* x_ic = x + static_cast<size_t>(ic_base + ic) * len;
                const float* w_ic = w_oc + static_cast<size_t>(ic) * kernel;
                for (int k = 0; k < kernel; ++k) {
                    const int idx = t_base + k * dilation;
                    if (idx >= 0 && idx < len) {
                        acc += x_ic[idx] * w_ic[k];
                    }
                }
            }
            y_oc[t] = acc;
        }
    }
}

void conv_transpose1d(const float* x, int in_ch, int len, const float* weight, const float* bias,
                      int out_ch, int kernel, int stride, int padding, float* y) {
    const int out_len = (len - 1) * stride - 2 * padding + kernel;
    if (out_len <= 0) return;

    for (int oc = 0; oc < out_ch; ++oc) {
        const float b = bias ? bias[oc] : 0.0f;
        float* y_oc = y + static_cast<size_t>(oc) * out_len;
        std::fill(y_oc, y_oc + out_len, b);
    }

    for (int ic = 0; ic < in_ch; ++ic) {
        const float* x_ic = x + static_cast<size_t>(ic) * len;
        const float* w_ic = weight + static_cast<size_t>(ic) * out_ch * kernel;
        for (int t = 0; t < len; ++t) {
            const float xv = x_ic[t];
            const int t_base = t * stride - padding;
            for (int oc = 0; oc < out_ch; ++oc) {
                const float* w_oc = w_ic + static_cast<size_t>(oc) * kernel;
                float* y_oc = y + static_cast<size_t>(oc) * out_len;
                for (int k = 0; k < kernel; ++k) {
                    const int t_out = t_base + k;
                    if (t_out >= 0 && t_out < out_len) {
                        y_oc[t_out] += xv * w_oc[k];
                    }
                }
            }
        }
    }
}

}  // namespace snac_ops

void SnacDecoder::release() {
    loaded_ = false;
    for (auto& cb : codebooks_) cb.clear();
    in_conv_ = {};
    blocks_.clear();
    out_snake_alpha_.clear();
    out_conv_ = {};
}

bool SnacDecoder::open(const core::ModelFile& mf, std::string& err) {
    const core::FileRange r = mf.range("audio/codec");
    if (r.empty()) {
        err = "model file has no audio/codec section";
        return false;
    }
    return open(r, err);
}

bool SnacDecoder::open(const core::FileRange& range, std::string& err) {
    release();
    err.clear();

    void* map = nullptr;
    platform::MappedFile mapping;
    bool mapped = false;
    size_t size = 0;

    auto cleanup_mem = [&]() {
        if (map && !mapped) platform::free_aligned(map);
        mapping.reset();
        map = nullptr;
    };
    auto fail = [&](const std::string& msg) {
        cleanup_mem();
        release();
        err = msg;
        return false;
    };

    const std::string& path = range.path;
    const uint64_t offset = range.offset;
    const uint64_t file_bytes = range.size();
    uint64_t whole = 0;
    if (!platform::file_size(path, whole)) return fail("cannot open " + path);
    if (file_bytes < 32 || offset > whole || file_bytes > whole - offset ||
        static_cast<uint64_t>(static_cast<size_t>(file_bytes)) != file_bytes) {
        return fail("cannot read " + path);
    }
    size = static_cast<size_t>(file_bytes);

    {
        constexpr size_t kAlign = 4096, kChunk = 16u << 20;
        const int dfd = platform::open_unbuffered(path);
        void* mem = nullptr;
        if (dfd >= 0 && offset % kAlign == 0 && size <= SIZE_MAX - (kAlign - 1)) {
            mem = platform::alloc_aligned((size + kAlign - 1) / kAlign * kAlign, kAlign);
        }
        if (mem != nullptr) {
            size_t got = 0;
            while (got < size) {
                const size_t want = std::min<size_t>(kChunk, (size - got + kAlign - 1) / kAlign * kAlign);
                const int64_t r = platform::pread(dfd, static_cast<uint8_t*>(mem) + got, want, offset + got);
                if (r <= 0) break;
                got += static_cast<size_t>(r);
            }
            if (got >= size) {
                map = mem;
                mapped = false;
            } else {
                platform::free_aligned(mem);
            }
        }
        if (dfd >= 0) platform::close_fd(dfd);
    }
    if (map == nullptr) {
        std::string why;
        platform::MapOptions window;
        window.offset = offset;
        window.bytes = file_bytes;
        auto m = platform::MappedFile::open_ro(path, &why, window);
        if (!m) return fail("cannot map " + path);
        mapping = std::move(*m);
        map = const_cast<uint8_t*>(mapping.data());
        mapped = true;
    }

    const uint8_t* base = static_cast<const uint8_t*>(map);
    Cursor c{base, base + size};
    if (c.get<uint32_t>() != 0x46554747u) return fail(path + " audio/codec is not a GGUF file");
    if (c.get<uint32_t>() != 3) return fail("unsupported GGUF version");
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();
    if (!c.ok || n_kv > static_cast<uint64_t>(c.end - c.p) / 12) return fail("truncated GGUF metadata");

    std::map<std::string, Value> kv;
    std::string arch;
    uint32_t align = 32;
    for (uint64_t i = 0; c.ok && i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t t = c.get<uint32_t>();
        if (t == 8) {
            const std::string s = c.str();
            if (key == "general.architecture") arch = s;
            continue;
        }
        kv[key] = read_value(c, t);
    }
    if (!c.ok) return fail("truncated GGUF metadata");
    if (arch != "snac" && arch != "audio_codec") {
        return fail("not a snac audio codec (architecture '" + arch + "')");
    }

    auto int_kv = [&](const char* k, int def) {
        auto it = kv.find(k);
        if (it == kv.end() || !it->second.num || !std::isfinite(it->second.d)) return def;
        return static_cast<int>(it->second.d);
    };

    cfg_ = SnacConfig{};
    cfg_.sample_rate = int_kv("snac.sample_rate", kSnacSampleRate);
    cfg_.codebook_size = int_kv("snac.codebook_size", kSnacCodebookSize);
    cfg_.latent_dim = int_kv("snac.latent_dim", 768);
    cfg_.decoder_dim = int_kv("snac.decoder_dim", 1024);
    cfg_.causal = int_kv("snac.causal", 0) != 0;

    if (auto it = kv.find("snac.rates"); it != kv.end() && !it->second.arr.empty()) {
        cfg_.rates.clear();
        for (double d : it->second.arr) cfg_.rates.push_back(static_cast<int>(d));
    }
    if (auto it = kv.find("snac.dilations"); it != kv.end() && !it->second.arr.empty()) {
        cfg_.dilations.clear();
        for (double d : it->second.arr) cfg_.dilations.push_back(static_cast<int>(d));
    }

    if (cfg_.sample_rate <= 0 || cfg_.codebook_size <= 0 || cfg_.latent_dim <= 0 ||
        cfg_.decoder_dim <= 0 || cfg_.rates.empty() || cfg_.dilations.empty()) {
        return fail("invalid snac hyper-parameters");
    }

    if (auto it = kv.find("general.alignment"); it != kv.end()) {
        const double a = it->second.d;
        if (!it->second.num || !std::isfinite(a) || a < 1.0 || a > static_cast<double>(1u << 24) ||
            std::floor(a) != a) {
            return fail("invalid general.alignment");
        }
        align = static_cast<uint32_t>(a);
        if ((align & (align - 1u)) != 0) return fail("general.alignment must be a power of two");
    }

    if (n_tensors > static_cast<uint64_t>(c.end - c.p) / 24) return fail("truncated GGUF tensor directory");
    struct Info {
        std::string name;
        uint32_t type;
        std::vector<int64_t> ne;
        uint64_t off;
    };
    std::vector<Info> infos;
    infos.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; c.ok && i < n_tensors; ++i) {
        Info t;
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        if (nd > 4) return fail("bad tensor rank");
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t dim = c.get<uint64_t>();
            if (dim == 0 || dim > static_cast<uint64_t>(INT64_MAX)) return fail("bad tensor dimension");
            t.ne.push_back(static_cast<int64_t>(dim));
        }
        t.type = c.get<uint32_t>();
        t.off = c.get<uint64_t>();
        infos.push_back(std::move(t));
    }
    if (!c.ok) return fail("truncated GGUF tensor directory");

    const size_t hdr = static_cast<size_t>(c.p - base);
    if (hdr > size || static_cast<size_t>(align - 1) > SIZE_MAX - hdr) {
        return fail("GGUF header exceeds file size");
    }
    const size_t data0 = (hdr + align - 1) / align * align;
    if (data0 > size) return fail("GGUF tensor data starts past end of file");
    const uint64_t avail = static_cast<uint64_t>(size - data0);

    std::map<std::string, TensorRef> tensors;
    for (auto& t : infos) {
        TensorRef r;
        r.name = t.name;
        r.type = t.type;
        r.ne = t.ne;
        const size_t esz = t.type == 0 ? 4 : (t.type == 1 || t.type == 30) ? 2 : 0;
        if (esz == 0) return fail("tensor " + t.name + " has unsupported type " + std::to_string(t.type));
        uint64_t elems = 1;
        for (int64_t d : r.ne) {
            if (d <= 0 || static_cast<uint64_t>(d) > UINT64_MAX / elems) {
                return fail("tensor " + t.name + " has invalid dimensions");
            }
            elems *= static_cast<uint64_t>(d);
        }
        if (elems > avail / esz) return fail("tensor " + t.name + " runs past end of file");
        r.bytes = static_cast<size_t>(elems * esz);
        if (t.off > avail || static_cast<uint64_t>(r.bytes) > avail - t.off) {
            return fail("tensor " + t.name + " runs past end of file");
        }
        r.data = base + data0 + static_cast<size_t>(t.off);
        tensors[t.name] = std::move(r);
    }

    auto load_vec = [&](const std::string& name, int64_t expected_elems, std::vector<float>& dst,
                        bool required) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            if (required) err = "missing tensor " + name;
            return !required;
        }
        if (expected_elems > 0 && it->second.elems() != expected_elems) {
            err = "tensor " + name + " has unexpected element count";
            return false;
        }
        return tensor_to_f32(it->second, dst, err);
    };

    auto load_conv = [&](const std::string& prefix, int in_ch, int out_ch, Conv1DWeights& cw,
                         bool is_transpose) -> bool {
        auto it = tensors.find(prefix + ".weight");
        if (it == tensors.end()) {
            err = "missing tensor " + prefix + ".weight";
            return false;
        }
        if (it->second.ne.size() != 3) {
            err = "tensor " + prefix + ".weight must be 3D";
            return false;
        }
        cw.in_ch = in_ch;
        cw.out_ch = out_ch;
        cw.kernel = static_cast<int>(it->second.ne[0]);
        if (is_transpose) {
            cw.groups = 1;
        } else {
            const int in_per_group = static_cast<int>(it->second.ne[1]);
            cw.groups = (in_per_group > 0 && in_ch % in_per_group == 0) ? (in_ch / in_per_group) : 1;
        }
        if (!tensor_to_f32(it->second, cw.weight, err)) return false;
        return load_vec(prefix + ".bias", out_ch, cw.bias, false);
    };

    for (int lvl = 0; lvl < 3; ++lvl) {
        const std::string name = "snac.codebook." + std::to_string(lvl) + ".weight";
        if (!load_vec(name, static_cast<int64_t>(cfg_.codebook_size) * cfg_.latent_dim, codebooks_[lvl], true)) {
            return fail(err);
        }
    }
    if (!load_conv("snac.in_conv", cfg_.latent_dim, cfg_.decoder_dim, in_conv_, false)) {
        return fail(err);
    }

    int ch = cfg_.decoder_dim;
    blocks_.resize(cfg_.rates.size());
    for (size_t i = 0; i < cfg_.rates.size(); ++i) {
        const int next_ch = ch / 2;
        if (next_ch <= 0) return fail("decoder_dim too small for number of upsample stages");
        const std::string bp = "snac.block." + std::to_string(i);
        auto& blk = blocks_[i];
        if (!load_vec(bp + ".snake.alpha", ch, blk.snake_alpha, true)) return fail(err);
        if (!load_conv(bp + ".up", ch, next_ch, blk.up_conv, true)) return fail(err);
        blk.res_units.resize(cfg_.dilations.size());
        for (size_t j = 0; j < cfg_.dilations.size(); ++j) {
            const std::string rp = bp + ".res." + std::to_string(j);
            auto& ru = blk.res_units[j];
            if (!load_vec(rp + ".snake1.alpha", next_ch, ru.snake1_alpha, true)) return fail(err);
            if (!load_conv(rp + ".conv1", next_ch, next_ch, ru.conv1, false)) return fail(err);
            if (!load_vec(rp + ".snake2.alpha", next_ch, ru.snake2_alpha, true)) return fail(err);
            if (!load_conv(rp + ".conv2", next_ch, next_ch, ru.conv2, false)) return fail(err);
        }
        ch = next_ch;
    }

    if (!load_vec("snac.out_snake.alpha", ch, out_snake_alpha_, true)) return fail(err);
    if (!load_conv("snac.out_conv", ch, 1, out_conv_, false)) return fail(err);

    cleanup_mem();
    loaded_ = true;
    return true;
}

void SnacDecoder::init_synthetic(const SnacConfig& cfg, float fill_scale) {
    release();
    cfg_ = cfg;

    auto fill_weights = [&](std::vector<float>& dst, size_t n, float seed) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = fill_scale * std::sin(seed + static_cast<float>(i) * 0.137f);
        }
    };
    auto fill_alpha = [&](std::vector<float>& dst, int ch) {
        dst.assign(static_cast<size_t>(ch), 1.0f);
    };

    for (int lvl = 0; lvl < 3; ++lvl) {
        fill_weights(codebooks_[lvl],
                     static_cast<size_t>(cfg_.codebook_size) * cfg_.latent_dim,
                     static_cast<float>(lvl + 1) * 1.1f);
    }

    in_conv_.in_ch = cfg_.latent_dim;
    in_conv_.out_ch = cfg_.decoder_dim;
    in_conv_.kernel = 7;
    in_conv_.groups = 1;
    fill_weights(in_conv_.weight, static_cast<size_t>(cfg_.decoder_dim) * cfg_.latent_dim * 7, 2.3f);
    in_conv_.bias.assign(static_cast<size_t>(cfg_.decoder_dim), 0.0f);

    int ch = cfg_.decoder_dim;
    blocks_.resize(cfg_.rates.size());
    for (size_t i = 0; i < cfg_.rates.size(); ++i) {
        const int rate = cfg_.rates[i];
        const int next_ch = ch / 2;
        auto& blk = blocks_[i];
        fill_alpha(blk.snake_alpha, ch);

        blk.up_conv.in_ch = ch;
        blk.up_conv.out_ch = next_ch;
        blk.up_conv.kernel = 2 * rate;
        blk.up_conv.groups = 1;
        fill_weights(blk.up_conv.weight,
                     static_cast<size_t>(ch) * next_ch * static_cast<size_t>(2 * rate),
                     3.7f + static_cast<float>(i));
        blk.up_conv.bias.assign(static_cast<size_t>(next_ch), 0.0f);

        blk.res_units.resize(cfg_.dilations.size());
        for (size_t j = 0; j < cfg_.dilations.size(); ++j) {
            auto& ru = blk.res_units[j];
            fill_alpha(ru.snake1_alpha, next_ch);
            ru.conv1.in_ch = next_ch;
            ru.conv1.out_ch = next_ch;
            ru.conv1.kernel = 7;
            ru.conv1.groups = 1;
            fill_weights(ru.conv1.weight,
                         static_cast<size_t>(next_ch) * next_ch * 7,
                         5.1f + static_cast<float>(i * 10 + j));
            ru.conv1.bias.assign(static_cast<size_t>(next_ch), 0.0f);

            fill_alpha(ru.snake2_alpha, next_ch);
            ru.conv2.in_ch = next_ch;
            ru.conv2.out_ch = next_ch;
            ru.conv2.kernel = 1;
            ru.conv2.groups = 1;
            fill_weights(ru.conv2.weight,
                         static_cast<size_t>(next_ch) * next_ch,
                         7.3f + static_cast<float>(i * 10 + j));
            ru.conv2.bias.assign(static_cast<size_t>(next_ch), 0.0f);
        }
        ch = next_ch;
    }

    fill_alpha(out_snake_alpha_, ch);
    out_conv_.in_ch = ch;
    out_conv_.out_ch = 1;
    out_conv_.kernel = 7;
    out_conv_.groups = 1;
    fill_weights(out_conv_.weight, static_cast<size_t>(ch) * 7, 9.9f);
    out_conv_.bias.assign(1, 0.0f);

    loaded_ = true;
}

bool SnacDecoder::decode_frames(const std::vector<OrpheusFrame>& frames, std::vector<float>& pcm_out,
                                std::string& err) const {
    if (!loaded_) {
        err = "SNAC decoder is not loaded";
        return false;
    }
    if (frames.empty()) {
        pcm_out.clear();
        return true;
    }

    const int n_frames = static_cast<int>(frames.size());
    const int vq_len = n_frames * 4;
    const int d = cfg_.latent_dim;

    // 1. 3-level RVQ codebook lookup + upsample/sum into [latent_dim, 4 * n_frames]
    std::vector<float> cur(static_cast<size_t>(d) * vq_len, 0.0f);
    for (int f = 0; f < n_frames; ++f) {
        const OrpheusFrame& fr = frames[static_cast<size_t>(f)];
        if (fr.level0 < 0 || fr.level0 >= cfg_.codebook_size ||
            fr.level1[0] < 0 || fr.level1[0] >= cfg_.codebook_size ||
            fr.level1[1] < 0 || fr.level1[1] >= cfg_.codebook_size ||
            fr.level2[0] < 0 || fr.level2[0] >= cfg_.codebook_size ||
            fr.level2[1] < 0 || fr.level2[1] >= cfg_.codebook_size ||
            fr.level2[2] < 0 || fr.level2[2] >= cfg_.codebook_size ||
            fr.level2[3] < 0 || fr.level2[3] >= cfg_.codebook_size) {
            err = "SNAC code index out of range";
            return false;
        }
        const float* cb0 = codebooks_[0].data() + static_cast<size_t>(fr.level0) * d;
        const float* cb1_0 = codebooks_[1].data() + static_cast<size_t>(fr.level1[0]) * d;
        const float* cb1_1 = codebooks_[1].data() + static_cast<size_t>(fr.level1[1]) * d;
        const float* cb2[4] = {
            codebooks_[2].data() + static_cast<size_t>(fr.level2[0]) * d,
            codebooks_[2].data() + static_cast<size_t>(fr.level2[1]) * d,
            codebooks_[2].data() + static_cast<size_t>(fr.level2[2]) * d,
            codebooks_[2].data() + static_cast<size_t>(fr.level2[3]) * d,
        };
        for (int sub = 0; sub < 4; ++sub) {
            const int t = f * 4 + sub;
            const float* cb1 = (sub < 2) ? cb1_0 : cb1_1;
            const float* c2 = cb2[sub];
            for (int c = 0; c < d; ++c) {
                cur[static_cast<size_t>(c) * vq_len + t] = cb0[c] + cb1[c] + c2[c];
            }
        }
    }

    int len = vq_len;
    std::vector<float> next;

    // 2. Initial Conv1D
    run_conv1d(cur.data(), len, in_conv_, 1, cfg_.causal, next);
    cur.swap(next);
    int ch = in_conv_.out_ch;

    // 3. Decoder blocks
    std::vector<float> tmp1, tmp2;
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const auto& blk = blocks_[i];
        const int rate = cfg_.rates[i];

        next.resize(cur.size());
        snac_ops::snake1d(cur.data(), blk.snake_alpha.data(), next.data(), ch, len);

        const int next_len = len * rate;
        const int next_ch = blk.up_conv.out_ch;
        cur.resize(static_cast<size_t>(next_ch) * next_len);
        snac_ops::conv_transpose1d(next.data(), ch, len, blk.up_conv.weight.data(),
                                   blk.up_conv.bias.empty() ? nullptr : blk.up_conv.bias.data(),
                                   next_ch, blk.up_conv.kernel, rate, rate / 2, cur.data());
        ch = next_ch;
        len = next_len;

        for (size_t j = 0; j < blk.res_units.size(); ++j) {
            const auto& ru = blk.res_units[j];
            const int dil = cfg_.dilations[j];

            tmp1.resize(cur.size());
            snac_ops::snake1d(cur.data(), ru.snake1_alpha.data(), tmp1.data(), ch, len);
            run_conv1d(tmp1.data(), len, ru.conv1, dil, cfg_.causal, tmp2);

            tmp1.resize(tmp2.size());
            snac_ops::snake1d(tmp2.data(), ru.snake2_alpha.data(), tmp1.data(), ch, len);
            run_conv1d(tmp1.data(), len, ru.conv2, 1, cfg_.causal, tmp2);

            for (size_t k = 0; k < cur.size(); ++k) {
                cur[k] += tmp2[k];
            }
        }
    }

    // 4. Final Snake1D + Conv1D + tanh clamp
    next.resize(cur.size());
    snac_ops::snake1d(cur.data(), out_snake_alpha_.data(), next.data(), ch, len);
    run_conv1d(next.data(), len, out_conv_, 1, cfg_.causal, pcm_out);
    for (float& s : pcm_out) {
        s = std::tanh(s);
    }
    return true;
}

bool SnacDecoder::decode_tokens(const int32_t* tokens, size_t n_tokens, std::vector<float>& pcm_out,
                                std::string& err) const {
    std::vector<OrpheusFrame> frames;
    parse_orpheus_tokens(tokens, n_tokens, frames);
    return decode_frames(frames, pcm_out, err);
}

}  // namespace basalt::audio
