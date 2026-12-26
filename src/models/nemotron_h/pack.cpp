// src/models/nemotron_h/pack.cpp - Nemotron-H / Nemotron-3 pack metadata and pattern parser.
#include "models/nemotron_h/pack.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::nemotron_h {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_ssm, int& n_attn, int& n_moe,
                   std::string& err) {
    blocks.clear();
    n_ssm = 0;
    n_attn = 0;
    n_moe = 0;
    if (pattern.empty()) {
        err = "hybrid_override_pattern is empty";
        return false;
    }
    blocks.reserve(pattern.size());
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M') {
            b.kind = LayerKind::Mamba2;
            b.ssm_idx = n_ssm++;
        } else if (c == '*') {
            b.kind = LayerKind::Attention;
            b.attn_idx = n_attn++;
        } else if (c == '-') {
            b.kind = LayerKind::Mlp;
        } else if (c == 'E') {
            b.kind = LayerKind::Moe;
            b.moe_idx = n_moe++;
        } else {
            err = std::string("hybrid_override_pattern: layer ") + std::to_string(i) + " is '" + c +
                  "' (expected M, *, -, or E)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "nemotron_h") {
        err = path + ": not a nemotron_h pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("nemotron_h." + s);
        if (!j && missing.empty()) missing = "nemotron_h." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const std::string& s, double d) { return num_or(kv->get("nemotron_h." + s), d); };

    Geometry& g = p.geo;
    if (const Json* j = k("hybrid_override_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) opt("feed_forward_length", 0.0);
    g.n_vocab = (int) opt("vocab_size", 0.0);
    if (g.n_vocab == 0) {
        if (const Json* toks = kv->get("tokenizer.ggml.tokens"); toks && toks->is_array())
            g.n_vocab = (int) toks->items.size();
    }
    g.context_length = (int64_t) opt("context_length", 131072.0);
    g.rms_eps = (float) opt("attention.layer_norm_rms_epsilon", 1e-5);
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.head_dim = (int) opt("attention.key_length", 128.0);
    g.ssm_state = (int) num("ssm.state_size");
    g.ssm_groups = (int) num("ssm.group_count");
    g.ssm_conv = (int) num("ssm.conv_kernel");
    g.ssm_inner = (int) num("ssm.inner_size");
    g.ssm_heads = (int) num("ssm.time_step_rank");
    g.ssm_head_dim = g.ssm_heads > 0 ? (g.ssm_inner / g.ssm_heads) : 0;
    g.dt_min = (float) opt("ssm.dt_min", 0.0);
    g.dt_max = (float) opt("ssm.dt_max", 1e30);
    g.n_expert = (int) opt("expert_count", 0.0);
    g.n_used = (int) opt("expert_used_count", 0.0);
    g.n_ff_exp = (int) opt("expert_feed_forward_length", 0.0);
    g.n_ff_shared = (int) opt("expert_shared_feed_forward_length", 0.0);
    g.n_latent = (int) opt("moe_latent_size", 0.0);
    g.routed_scale = (float) opt("expert_weights_scale", 1.0);
    if (const Json* j = kv->get("nemotron_h.norm_topk_prob")) g.norm_topk_prob = j->is_number() ? j->num() != 0 : j->b;

    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }

    int n_ssm = 0, n_attn = 0, n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_ssm, n_attn, n_moe, err)) return false;
    g.n_moe = n_moe;

    if (g.n_layers != (int) g.blocks.size() || g.n_embd <= 0 || g.n_vocab <= 0 || g.ssm_state <= 0 ||
        g.ssm_state > 128 || g.ssm_groups <= 0 || g.ssm_heads <= 0 || (g.ssm_heads % g.ssm_groups) != 0 ||
        g.ssm_head_dim <= 0 || g.ssm_conv != 4 || g.n_head <= 0 || g.n_kv <= 0 || (g.n_head % g.n_kv) != 0) {
        err = path + ": unsupported nemotron_h geometry";
        return false;
    }
    if (g.n_moe > 0 && (g.n_expert <= 0 || g.n_used <= 0 || g.n_ff_exp <= 0)) {
        err = path + ": nemotron_h MoE layers require expert_count, expert_used_count, expert_feed_forward_length";
        return false;
    }

    p.tensors.clear();
    const core::ModelFile::Section* gguf_sec = p.file.find("gguf");
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        if (!gguf_sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = gguf_sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    p.experts.clear();
    if (g.n_moe > 0) {
        if (!p.file.find("experts")) {
            err = path + ": missing experts section for MoE model";
            return false;
        }
        p.experts_range = p.file.range("experts");
        const Json* el = meta.get("experts_layout");
        if (el && el->is_array()) {
            for (const Json& item : el->items) {
                ExpertLayer ex;
                ex.gu_type = (int) num_or(item.get("gu_type"), 0.0);
                ex.d_type = (int) num_or(item.get("d_type"), 0.0);
                ex.offset = (uint64_t) num_or(item.get("offset"), 0.0);
                ex.blob_bytes = (uint64_t) num_or(item.get("blob_bytes"), 0.0);
                p.experts.push_back(ex);
            }
        }
    }
    return true;
}

}  // namespace basalt::models::nemotron_h
