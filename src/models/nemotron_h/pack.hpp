// src/models/nemotron_h/pack.hpp - Nemotron-H / Nemotron-3 .caldera pack geometry and tensor layout.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemotron_h {

/// Layer type per character of `hybrid_override_pattern`:
///   M = Mamba-2 SSM, * = pure NoPE GQA, - = ReLU^2 dense MLP, E = ReLU^2 MoE (+ optional latent & shared expert).
enum class LayerKind : int { Mamba2, Attention, Mlp, Moe };

struct Block {
    int layer = 0;
    LayerKind kind = LayerKind::Mamba2;
    int ssm_idx = -1;
    int attn_idx = -1;
    int moe_idx = -1;
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;

    // Pure NoPE GQA
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 128;

    // Mamba-2 SSM
    int ssm_heads = 0;
    int ssm_head_dim = 64;
    int ssm_state = 128;
    int ssm_groups = 8;
    int ssm_conv = 4;
    int ssm_inner = 0;
    float dt_min = 0.0f;
    float dt_max = 1e30f;

    // ReLU^2 MoE (optional moe_latent_size for Nemotron-3-Super-120B-A12B)
    int n_expert = 0;
    int n_used = 0;
    int n_ff_exp = 0;
    int n_ff_shared = 0;
    int n_latent = 0;
    int n_moe = 0;
    float routed_scale = 1.0f;
    bool norm_topk_prob = false;

    int mamba_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == LayerKind::Mamba2;
        return n;
    }
    int attn_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == LayerKind::Attention;
        return n;
    }
    int mlp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == LayerKind::Mlp;
        return n;
    }
    int moe_layers() const { return n_moe; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0;
    int d_type = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Parse `hybrid_override_pattern` (M, *, -, E) into per-layer blocks.
bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_ssm, int& n_attn, int& n_moe,
                   std::string& err);

/// Open a `.caldera` pack and populate `p`.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::nemotron_h
