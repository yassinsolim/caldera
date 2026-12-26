// src/models/nemotron_h/meta.hpp - metadata validation and description for Nemotron-H / Nemotron-3 packs.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::nemotron_h {

inline constexpr const char* kArch = "nemotron_h";

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string(kArch) + "." + suffix);
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
                          "ssm.state_size", "ssm.group_count", "ssm.conv_kernel", "ssm.inner_size",
                          "ssm.time_step_rank"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    const MetaValue* pat = key(g, "hybrid_override_pattern");
    if (!pat || pat->s.empty()) return std::string("missing ") + kArch + ".hybrid_override_pattern";
    if (pat->s.size() != (size_t) key_u(g, "block_count"))
        return std::string(kArch) + ".hybrid_override_pattern length does not match block_count";
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    d.n_vocab = (int64_t) key_u(g, "vocab_size");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::nemotron_h
