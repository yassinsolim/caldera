// tests/models/llama_qwen3/config_test.cpp - metadata parsing and layout checks for Llama-3, Qwen3, Qwen2.5, Phi-4, Orpheus-3B.
#include "models/llama_qwen3/meta.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace basalt;
using namespace basalt::models::llama_qwen3;

struct GgufBuilder {
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;
    };
    std::vector<Kv> kvs;

    static void push_u32(std::vector<uint8_t>& b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
    static void push_u64(std::vector<uint8_t>& b, uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
    static void push_f32(std::vector<uint8_t>& b, float f) {
        uint32_t v = 0;
        std::memcpy(&v, &f, 4);
        push_u32(b, v);
    }
    static void push_str(std::vector<uint8_t>& b, const std::string& s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> p;
        push_str(p, v);
        kvs.push_back({k, 8, std::move(p)});
    }
    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> p;
        push_u32(p, v);
        kvs.push_back({k, 4, std::move(p)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> p;
        push_f32(p, v);
        kvs.push_back({k, 6, std::move(p)});
    }
    void add_bool(const std::string& k, bool v) {
        std::vector<uint8_t> p = {uint8_t(v ? 1 : 0)};
        kvs.push_back({k, 7, std::move(p)});
    }
    void add_vocab(uint64_t count) {
        std::vector<uint8_t> p;
        push_u32(p, 8);          // element type: STRING
        push_u64(p, count);
        for (uint64_t i = 0; i < count; ++i) push_str(p, "t");
        kvs.push_back({"tokenizer.ggml.tokens", 9, std::move(p)});
    }

    std::string write_temp(const std::string& tag) const {
        std::string path = "/tmp/llama_qwen3_cfg_" + tag + "_" + std::to_string(::getpid()) + ".gguf";
        std::vector<uint8_t> buf;
        buf.push_back('G');
        buf.push_back('G');
        buf.push_back('U');
        buf.push_back('F');
        push_u32(buf, 3);
        push_u64(buf, 0);              // tensor_count
        push_u64(buf, kvs.size());     // kv_count
        for (const auto& kv : kvs) {
            push_str(buf, kv.key);
            push_u32(buf, kv.type);
            buf.insert(buf.end(), kv.payload.begin(), kv.payload.end());
        }
        while (buf.size() % 32 != 0) buf.push_back(0);
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        os.write((const char*) buf.data(), (std::streamsize) buf.size());
        return path;
    }
};

struct Expected {
    const char* name;
    const char* arch;
    int n_layers;
    int n_embd;
    int n_ff;
    int n_head;
    int n_kv;
    int head_dim;
    int n_vocab;
    float rope_theta;
    float eps;
    int sliding_window;
    bool qk_norm;
    bool attention_bias;
    bool tie_word_embeddings;
};

bool check_model(const Expected& e) {
    GgufBuilder b;
    const std::string a = e.arch;
    b.add_str("general.architecture", a);
    b.add_u32(a + ".block_count", (uint32_t) e.n_layers);
    b.add_u32(a + ".embedding_length", (uint32_t) e.n_embd);
    b.add_u32(a + ".feed_forward_length", (uint32_t) e.n_ff);
    b.add_u32(a + ".attention.head_count", (uint32_t) e.n_head);
    b.add_u32(a + ".attention.head_count_kv", (uint32_t) e.n_kv);
    b.add_u32(a + ".attention.key_length", (uint32_t) e.head_dim);
    b.add_u32(a + ".attention.value_length", (uint32_t) e.head_dim);
    b.add_u32(a + ".context_length", 32768);
    b.add_u32(a + ".rope.dimension_count", (uint32_t) e.head_dim);
    b.add_f32(a + ".rope.freq_base", e.rope_theta);
    b.add_f32(a + ".attention.layer_norm_rms_epsilon", e.eps);
    if (e.sliding_window > 0) b.add_u32(a + ".attention.sliding_window", (uint32_t) e.sliding_window);
    if (e.tie_word_embeddings) b.add_bool(a + ".tie_word_embeddings", true);
    b.add_vocab((uint64_t) e.n_vocab);

    const std::string path = b.write_temp(e.name);
    GgufFile g(path);
    std::remove(path.c_str());

    std::string err;
    const LayoutSummary s = layout_summary(g, err);
    if (!err.empty()) {
        std::fprintf(stderr, "FAIL %s: %s\n", e.name, err.c_str());
        return false;
    }
    const model::ModelDesc d = describe_meta(g);
    if (d.arch != e.arch || d.n_layers != e.n_layers || d.n_embd != e.n_embd || d.n_vocab != e.n_vocab) {
        std::fprintf(stderr, "FAIL %s: describe_meta mismatch\n", e.name);
        return false;
    }
    if (s.n_layers != e.n_layers || s.n_embd != e.n_embd || s.n_ff != e.n_ff || s.n_head != e.n_head ||
        s.n_kv != e.n_kv || s.head_dim != e.head_dim || s.n_vocab != e.n_vocab ||
        s.sliding_window != e.sliding_window || s.qk_norm != e.qk_norm ||
        s.attention_bias != e.attention_bias || s.tie_word_embeddings != e.tie_word_embeddings) {
        std::fprintf(stderr, "FAIL %s: layout_summary mismatch\n", e.name);
        return false;
    }
    const int64_t want_kv = (int64_t) 2 * e.n_layers * e.n_kv * e.head_dim * 2;
    if (s.kv_bytes_per_token_f16 != want_kv) {
        std::fprintf(stderr, "FAIL %s: kv_bytes_per_token_f16=%lld want %lld\n",
                     e.name, (long long) s.kv_bytes_per_token_f16, (long long) want_kv);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    const Expected cases[] = {
        {"llama31_8b",  "llama", 32, 4096, 14336, 32,  8, 128, 128256, 500000.0f,  1e-5f, 0, false, false, false},
        {"qwen3_4b",    "qwen3", 36, 2560,  9728, 32,  8, 128, 151936, 1000000.0f, 1e-6f, 0, true,  false, true},
        {"qwen3_8b",    "qwen3", 36, 4096, 12288, 32,  8, 128, 151936, 1000000.0f, 1e-6f, 0, true,  false, false},
        {"qwen3_32b",   "qwen3", 64, 5120, 25600, 64,  8, 128, 151936, 1000000.0f, 1e-6f, 0, true,  false, false},
        {"qwen25_7b",   "qwen2", 28, 3584, 18944, 28,  4, 128, 152064, 1000000.0f, 1e-6f, 0, false, true,  false},
        {"phi4_14b",    "phi3",  40, 5120, 17920, 40, 10, 128, 100352, 250000.0f,  1e-5f, 0, false, false, false},
        {"orpheus_3b",  "llama", 28, 3072,  8192, 24,  8, 128, 156939, 500000.0f,  1e-5f, 0, false, false, false},
        {"mistral_sw",  "mistral", 32, 4096, 14336, 32, 8, 128, 32768, 1000000.0f, 1e-5f, 4096, false, false, false},
    };
    for (const auto& c : cases) {
        if (!check_model(c)) return 1;
    }

    // Check linear_type_error guards
    if (linear_type_error("blk.0.attn_q", kTypeQ8_0, 4096, 4096) != "") return 1;
    if (linear_type_error("blk.0.attn_q", kTypeNvfp4, 4096, 4096).empty()) return 1;
    if (linear_type_error("blk.0.attn_q", kTypeF8, 4096, 128).empty()) return 1;
    if (linear_type_error("blk.0.attn_q", kTypeF8, 4096, 4096) != "") return 1;

    std::printf("llama_qwen3_config_test: all %zu configs passed\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
