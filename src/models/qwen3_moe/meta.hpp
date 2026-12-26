// src/models/qwen3_moe/meta.hpp - metadata parsing and layout geometry for generic sparse MoE transformers
// (Qwen3-30B-A3B, Qwen3-235B-A22B, GPT-OSS-20B, GPT-OSS-120B, Mixtral-8x7B). Runtime-free so CPU tests can check it.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::qwen3_moe {

constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45;

inline bool is_supported_arch(const std::string& arch) {
    return arch == "qwen3_moe" || arch == "qwen3moe" || arch == "gpt_oss" || arch == "gpt-oss" || arch == "mixtral";
}

inline std::string arch_prefix(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    if (!a || !is_supported_arch(a->s)) return {};
    return a->s;
}

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    const std::string p = arch_prefix(g);
    if (!p.empty()) {
        if (const MetaValue* v = g.get(p + "." + suffix)) return v;
    }
    return g.get(std::string("qwen3_moe.") + suffix);
}

inline uint64_t key_u(const GgufFile& g, const char* suffix, uint64_t fallback = 0) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : fallback;
}

inline bool key_b(const GgufFile& g, const char* suffix, bool fallback = false) {
    const MetaValue* v = key(g, suffix);
    if (!v) return fallback;
    return v->u != 0;
}

inline std::string key_s(const GgufFile& g, const char* suffix, const std::string& fallback = {}) {
    const MetaValue* v = key(g, suffix);
    return (v && !v->s.empty()) ? v->s : fallback;
}

inline uint64_t expert_ff_len(const GgufFile& g) {
    const uint64_t eff = key_u(g, "expert_feed_forward_length", 0);
    return eff > 0 ? eff : key_u(g, "feed_forward_length", 0);
}

inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "qwen3_moe: " + base + ".weight is NVFP4 in ggml blocks, from a pack older than NVFP4_PLANES: re-convert";
    if (type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8 && type != kTypeBf16)
        return "qwen3_moe: " + base + ".weight is " + ggml_type_name(type) +
               "; the dense kernels read Q8_0, NVFP4_PLANES, F8_E4M3 (and BF16 for tied output)";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "qwen3_moe: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
               " (planes need rows in 128s and 64-value groups)";
    if (type == kTypeF8 && cols % 256 != 0)
        return "qwen3_moe: " + base + ".weight: F8_E4M3 rows of " + std::to_string(cols) + " values (multiples of 256)";
    return {};
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (!is_supported_arch(arch->s))
        return "architecture is '" + arch->s + "', expected qwen3_moe, qwen3moe, gpt_oss, gpt-oss, or mixtral";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "expert_count", "expert_used_count"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero ") + arch->s + "." + k;
    }
    if (expert_ff_len(g) == 0)
        return std::string("missing or zero ") + arch->s + ".expert_feed_forward_length";
    const uint64_t ne = key_u(g, "expert_count");
    const uint64_t nu = key_u(g, "expert_used_count");
    if (nu > ne)
        return "invalid expert_used_count (" + std::to_string(nu) + ") > expert_count (" + std::to_string(ne) + ")";
    const uint64_t nh = key_u(g, "attention.head_count");
    const uint64_t nkv = key_u(g, "attention.head_count_kv", nh);
    if (nkv == 0 || nh % nkv != 0)
        return "invalid attention.head_count_kv (" + std::to_string(nkv) + ") for head_count " + std::to_string(nh);
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    const MetaValue* arch = g.get("general.architecture");
    d.arch = arch ? arch->s : "qwen3_moe";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) expert_ff_len(g);
    d.n_expert_shared = key_u(g, "expert_shared_feed_forward_length", 0) > 0 ? 1 : 0;
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    const std::string meta_err = validate_meta(g);
    if (!meta_err.empty()) {
        err = meta_err;
        return o;
    }
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.moe_experts = (int) key_u(g, "expert_count");
    o.moe_used = (int) key_u(g, "expert_used_count");
    o.moe_ff = (int) expert_ff_len(g);
    o.n_ff = (int) key_u(g, "expert_shared_feed_forward_length", 0);
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv", (uint64_t) o.n_head);
    const int default_hd = o.n_head > 0 ? o.n_embd / o.n_head : 0;
    o.head_dim = (int) key_u(g, "attention.key_length", (uint64_t) default_hd);
    o.gated_attn = false;
    o.sliding_window = (int) key_u(g, "attention.sliding_window", 0);
    o.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    else o.eps = 1e-5f;
    o.rope.rot = (int) key_u(g, "rope.dimension_count", (uint64_t) o.head_dim);
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    else o.rope.theta = 10000.0f;
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    if (err.empty()) err = o.check();
    return o;
}

struct LayoutSummary {
    int n_layers = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int q_dim = 0;
    int kv_dim = 0;
    int n_vocab = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shared = 0;
    int sliding_window = 0;
    bool qk_norm = false;
    bool attention_bias = false;
    bool norm_topk_prob = false;
    bool has_shared_expert = false;
    bool tie_word_embeddings = false;
    std::string expert_act = "swiglu";
    int64_t kv_bytes_per_token_f16 = 0;
};

inline LayoutSummary layout_summary(const GgufFile& g, std::string& err) {
    LayoutSummary s;
    err = validate_meta(g);
    if (!err.empty()) return s;
    s.n_layers = (int) key_u(g, "block_count");
    s.n_embd = (int) key_u(g, "embedding_length");
    s.n_head = (int) key_u(g, "attention.head_count");
    s.n_kv = (int) key_u(g, "attention.head_count_kv", (uint64_t) s.n_head);
    const int default_hd = s.n_head > 0 ? s.n_embd / s.n_head : 0;
    s.head_dim = (int) key_u(g, "attention.key_length", (uint64_t) default_hd);
    s.q_dim = s.n_head * s.head_dim;
    s.kv_dim = s.n_kv * s.head_dim;
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) s.n_vocab = (int) t->count;
    s.n_expert = (int) key_u(g, "expert_count");
    s.n_expert_used = (int) key_u(g, "expert_used_count");
    s.n_ff_exp = (int) expert_ff_len(g);
    s.n_ff_shared = (int) key_u(g, "expert_shared_feed_forward_length", 0);
    s.has_shared_expert = s.n_ff_shared > 0;
    s.sliding_window = (int) key_u(g, "attention.sliding_window", 0);
    const std::string arch = arch_prefix(g);
    const bool is_qwen3 = (arch == "qwen3_moe" || arch == "qwen3moe");
    const bool is_gpt_oss = (arch == "gpt_oss" || arch == "gpt-oss");
    s.qk_norm = key_b(g, "attention.qk_norm", is_qwen3) || g.find("blk.0.attn_q_norm.weight") != nullptr;
    s.attention_bias = key_b(g, "attention.bias", is_gpt_oss) || g.find("blk.0.attn_q.bias") != nullptr;
    s.norm_topk_prob = key_b(g, "norm_topk_prob", is_qwen3);
    s.expert_act = key_s(g, "expert_activation", is_gpt_oss ? "geglu" : "swiglu");
    s.tie_word_embeddings = key_b(g, "tie_word_embeddings", false);
    if (!s.tie_word_embeddings && !g.tensors().empty() && g.find("output.weight") == nullptr) {
        s.tie_word_embeddings = true;
    }
    s.kv_bytes_per_token_f16 = (int64_t) 2 * s.n_layers * s.n_kv * s.head_dim * 2;
    return s;
}

}  // namespace basalt::models::qwen3_moe
