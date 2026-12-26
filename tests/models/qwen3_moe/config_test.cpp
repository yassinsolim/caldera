// tests/models/qwen3_moe/config_test.cpp - metadata parsing and layout checks for Qwen3-MoE, GPT-OSS, and Mixtral.
#include "models/qwen3_moe/meta.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace basalt;
using namespace basalt::models::qwen3_moe;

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
        push_u32(p, 8);
        push_u64(p, count);
        for (uint64_t i = 0; i < count; ++i) push_str(p, "t");
        kvs.push_back({"tokenizer.ggml.tokens", 9, std::move(p)});
    }

    std::string write_temp(const std::string& tag) const {
        std::string path = (std::filesystem::temp_directory_path() / ("qwen3_moe_cfg_" + tag + ".gguf")).string();
        std::vector<uint8_t> buf;
        buf.push_back('G');
        buf.push_back('G');
        buf.push_back('U');
        buf.push_back('F');
        push_u32(buf, 3);
        push_u64(buf, 0);
        push_u64(buf, kvs.size());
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
    int n_expert;
    int n_expert_used;
    int n_ff_exp;
    int n_ff_shared;
    int n_head;
    int n_kv;
    int head_dim;
    int n_vocab;
    float rope_theta;
    float eps;
    int sliding_window;
    bool qk_norm;
    bool attention_bias;
    bool norm_topk_prob;
    const char* expert_act;
};

bool check_model(const Expected& e) {
    GgufBuilder b;
    const std::string a = e.arch;
    b.add_str("general.architecture", a);
    b.add_u32(a + ".block_count", (uint32_t) e.n_layers);
    b.add_u32(a + ".embedding_length", (uint32_t) e.n_embd);
    b.add_u32(a + ".expert_count", (uint32_t) e.n_expert);
    b.add_u32(a + ".expert_used_count", (uint32_t) e.n_expert_used);
    b.add_u32(a + ".expert_feed_forward_length", (uint32_t) e.n_ff_exp);
    if (e.n_ff_shared > 0) b.add_u32(a + ".expert_shared_feed_forward_length", (uint32_t) e.n_ff_shared);
    b.add_u32(a + ".attention.head_count", (uint32_t) e.n_head);
    b.add_u32(a + ".attention.head_count_kv", (uint32_t) e.n_kv);
    b.add_u32(a + ".attention.key_length", (uint32_t) e.head_dim);
    b.add_u32(a + ".attention.value_length", (uint32_t) e.head_dim);
    b.add_u32(a + ".context_length", 32768);
    b.add_u32(a + ".rope.dimension_count", (uint32_t) e.head_dim);
    b.add_f32(a + ".rope.freq_base", e.rope_theta);
    b.add_f32(a + ".attention.layer_norm_rms_epsilon", e.eps);
    if (e.sliding_window > 0) b.add_u32(a + ".attention.sliding_window", (uint32_t) e.sliding_window);
    b.add_bool(a + ".attention.qk_norm", e.qk_norm);
    b.add_bool(a + ".attention.bias", e.attention_bias);
    b.add_bool(a + ".norm_topk_prob", e.norm_topk_prob);
    b.add_str(a + ".expert_activation", e.expert_act);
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
    if (d.arch != e.arch || d.n_layers != e.n_layers || d.n_embd != e.n_embd ||
        d.n_expert != e.n_expert || d.n_expert_used != e.n_expert_used ||
        d.n_ff_exp != e.n_ff_exp || d.n_vocab != e.n_vocab) {
        std::fprintf(stderr, "FAIL %s: describe_meta mismatch\n", e.name);
        return false;
    }
    if (s.n_layers != e.n_layers || s.n_embd != e.n_embd || s.n_expert != e.n_expert ||
        s.n_expert_used != e.n_expert_used || s.n_ff_exp != e.n_ff_exp ||
        s.n_ff_shared != e.n_ff_shared || s.n_head != e.n_head || s.n_kv != e.n_kv ||
        s.head_dim != e.head_dim || s.n_vocab != e.n_vocab || s.sliding_window != e.sliding_window ||
        s.qk_norm != e.qk_norm || s.attention_bias != e.attention_bias ||
        s.norm_topk_prob != e.norm_topk_prob || s.expert_act != e.expert_act) {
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
        {"qwen3_30b_a3b",   "qwen3_moe", 48, 2048, 128, 8,  768, 0, 32, 4, 128, 151936, 1000000.0f, 1e-6f,   0, true,  false, true,  "swiglu"},
        {"qwen3_235b_a22b", "qwen3moe",  94, 4096, 128, 8, 1536, 0, 64, 4, 128, 151936, 1000000.0f, 1e-6f,   0, true,  false, true,  "swiglu"},
        {"gpt_oss_20b",     "gpt_oss",   24, 2880,  32, 4, 2880, 0, 64, 8,  64, 201088,  150000.0f, 1e-5f, 128, false, true,  false, "geglu"},
        {"gpt_oss_120b",    "gpt-oss",   36, 2880, 128, 4, 2880, 0, 64, 8,  64, 201088,  150000.0f, 1e-5f, 128, false, true,  false, "geglu"},
        {"mixtral_8x7b",    "mixtral",   32, 4096,   8, 2, 14336, 0, 32, 8, 128,  32000, 1000000.0f, 1e-5f,   0, false, false, false, "swiglu"},
    };
    for (const auto& c : cases) {
        if (!check_model(c)) return 1;
    }

    if (linear_type_error("blk.0.attn_q", kTypeQ8_0, 4096, 4096) != "") return 1;
    if (linear_type_error("blk.0.attn_q", kTypeNvfp4, 4096, 4096).empty()) return 1;
    if (linear_type_error("blk.0.attn_q", kTypeF8, 4096, 128).empty()) return 1;
    if (linear_type_error("blk.0.attn_q", kTypeF8, 4096, 4096) != "") return 1;

    std::printf("qwen3_moe_config_test: all %zu configs passed\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
