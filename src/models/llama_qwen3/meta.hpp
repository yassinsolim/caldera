// src/models/llama_qwen3/meta.hpp - metadata parsing and layout geometry for standard dense GQA transformers
// (Llama-3, Qwen3, Qwen2.5, Mistral, Phi-4, and generic llama_qwen3 packs). Runtime-free so CPU tests can check it.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::llama_qwen3 {

constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45;

inline bool is_supported_arch(const std::string& arch) {
    return arch == "llama_qwen3" || arch == "llama" || arch == "qwen3" || arch == "qwen2" || arch == "phi3" || arch == "mistral";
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
    return g.get(std::string("llama_qwen3.") + suffix);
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

inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "llama_qwen3: " + base + ".weight is NVFP4 in ggml blocks, from a pack older than NVFP4_PLANES: re-convert";
    if (type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8 && type != kTypeBf16)
        return "llama_qwen3: " + base + ".weight is " + ggml_type_name(type) +
               "; the dense kernels read Q8_0, NVFP4_PLANES, F8_E4M3 (and BF16 for tied output)";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "llama_qwen3: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
               " (planes need rows in 128s and 64-value groups)";
    if (type == kTypeF8 && cols % 256 != 0)
        return "llama_qwen3: " + base + ".weight: F8_E4M3 rows of " + std::to_string(cols) + " values (multiples of 256)";
    return {};
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (!is_supported_arch(arch->s))
        return "architecture is '" + arch->s + "', expected llama_qwen3, llama, qwen3, qwen2, phi3, or mistral";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero ") + arch->s + "." + k;
    }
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
    d.arch = arch ? arch->s : "llama_qwen3";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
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
    o.n_ff = (int) key_u(g, "feed_forward_length");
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
    int n_ff = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int q_dim = 0;
    int kv_dim = 0;
    int n_vocab = 0;
    int sliding_window = 0;
    bool qk_norm = false;
    bool attention_bias = false;
    bool tie_word_embeddings = false;
    int64_t kv_bytes_per_token_f16 = 0;
};

inline LayoutSummary layout_summary(const GgufFile& g, std::string& err) {
    LayoutSummary s;
    const dense::Geometry geom = geometry(g, err);
    if (!err.empty()) return s;
    s.n_layers = geom.n_layers;
    s.n_embd = geom.n_embd;
    s.n_ff = geom.n_ff;
    s.n_head = geom.n_head;
    s.n_kv = geom.n_kv;
    s.head_dim = geom.head_dim;
    s.q_dim = geom.n_head * geom.head_dim;
    s.kv_dim = geom.n_kv * geom.head_dim;
    s.n_vocab = geom.n_vocab;
    s.sliding_window = geom.sliding_window;
    const std::string arch = arch_prefix(g);
    s.qk_norm = key_b(g, "attention.qk_norm", arch == "qwen3") || g.find("blk.0.attn_q_norm.weight") != nullptr;
    s.attention_bias = key_b(g, "attention.bias", arch == "qwen2") || g.find("blk.0.attn_q.bias") != nullptr;
    s.tie_word_embeddings = key_b(g, "tie_word_embeddings", false);
    if (!s.tie_word_embeddings && !g.tensors().empty() && g.find("output.weight") == nullptr) {
        s.tie_word_embeddings = true;
    }
    // 2 tensors (K and V) * n_layers * n_kv * head_dim * 2 bytes (FP16)
    s.kv_bytes_per_token_f16 = (int64_t) 2 * s.n_layers * s.n_kv * s.head_dim * 2;
    return s;
}

}  // namespace basalt::models::llama_qwen3
