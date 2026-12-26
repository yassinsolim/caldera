// src/models/qwen3_moe/adapter.cpp - generic sparse MoE transformer adapter (Qwen3-30B-A3B, Qwen3-235B-A22B, GPT-OSS, Mixtral).
#include "models/qwen3_moe/adapter.hpp"
#include "models/qwen3_moe/meta.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::qwen3_moe {
namespace {

constexpr int kMaxRunning = 64;

uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

bool on_card(const std::string& name, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && name.starts_with("output");
}

dense::Options run_options(const dense::Geometry& g, const std::string& arch, int64_t max_context, int sessions,
                           const std::string& kv, int64_t kv_resident) {
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = 0;
    o.draft = false;
    o.drafter = dense::Drafter::None;
    o.vision = false;
    o.kv_int8 = kv == "int8" || kv == "nvfp4";
    o.kv_fp4 = kv == "nvfp4";
    o.kv_k8v5 = kv == "k8v5";
    o.kv_resident = kv_resident;
    o.arch = arch.empty() ? "qwen3_moe" : arch;
    (void) g;
    return o;
}

class Loaded final : public model::LoadedModel {
  public:
    ~Loaded() override {
        model_.reset();
        for (auto& [dev, b] : blocks_) {
            const core::OnDevice on(dev);
            cudaFree(b.base);
        }
        if (experts_dev_) cudaFree(experts_dev_);
        if (embd_) cudaFreeHost(embd_);
        if (embd_dev_) {
            const core::OnDevice on(embd_dev_id_);
            cudaFree(embd_dev_);
        }
    }

    const model::ModelDesc& desc() const override { return desc_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>&) override {
        std::string err;
        if (req.paths.empty()) return {model::Status::Error, "qwen3_moe: no model path"};
        const program::VramReserve vr = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, 0, 0);
        program::log_vram_reserve("basalt qwen3_moe", vr);
        if (!plan_load(req, vr, reads, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        const program::VramReserve vr = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, 0, 0);
        const uint64_t reserve = (uint64_t) vr.mib << 20;
        for (int i = 0; i < std::max(req.sessions, 1); ++i) {
            std::string err;
            if (i > 0 && !dense::room_for_session(*model_, reserve)) {
                basalt::log::info("basalt qwen3_moe", "%d slots of %d: the next would leave the KV pool short of one "
                                  "conversation of the whole context", i, req.sessions);
                break;
            }
            std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
            if (!s) return {model::Status::Error, err};
            sessions.push_back(std::move(s));
        }
        if (std::string err; !dense::size_kv_pool(*model_, reserve, err))
            return {model::Status::Error, err};
        return {};
    }

  private:
    bool plan_load(const model::LoadRequest& req, const program::VramReserve& vr, core::LoadPlan& reads, std::string& err) {
        const std::string& path = req.paths.front();
        const GgufFile gg(path);
        desc_ = describe_meta(gg);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) return false;

        const std::string arch = arch_prefix(gg);
        g.rope.scaling.freq_base = g.rope.theta;
        g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 8192);
        if (!model::resolve_rope_scaling(req.rope, model::rope_keys(gg, arch.c_str()), req.max_context, "basalt qwen3_moe",
                                         g.rope.scaling, err)) {
            err = "qwen3_moe: " + err;
            return false;
        }
        g.rope.theta = (float) g.rope.scaling.freq_base;
        const int64_t longest = g.rope.scaling.type == kernels::RopeScalingType::None
                                    ? g.context_length
                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
        if (longest > 0 && req.max_context > longest) {
            err = "qwen3_moe: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
                  std::to_string((long long) longest);
            return false;
        }
        if (g.n_ff == 0) {
            err = "qwen3_moe: dense runtime requires a shared expert (expert_shared_feed_forward_length > 0)";
            return false;
        }

        for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
        dense::Options o = run_options(g, arch, req.max_context, req.sessions, req.kv, req.kv_resident);
        o.kv_pool = req.kv_pool && o.kv_resident == 0;

        plan_file_ = plan_.file(path);
        if (!plan_experts(path, g, err)) return false;

        dense::Weights w;
        const int H = g.n_embd;

        const TensorInfo* te = need(gg, "token_embd.weight", kTypeBf16, (int64_t) H * g.n_vocab, err);
        if (!te) return false;
        const uint64_t embd_bytes = tensor_payload_bytes(*te);
        core::LoadItem embd_it;
        embd_it.file = plan_file_;
        embd_it.off = gg.data_start() + te->offset;
        embd_it.bytes = embd_bytes;
        core::MappedTable embd;
        {
            int main_dev = 0;
            if (!req.gpus.cards.empty()) main_dev = req.gpus.cards[0].device;
            else (void) cudaGetDevice(&main_dev);
            const core::OnDevice on(main_dev);
            auto alloc_embd = [&](uint64_t b) -> void* {
                void* p = nullptr;
                if (cudaMalloc(&p, b) != cudaSuccess) return nullptr;
                embd_dev_ = p;
                return p;
            };
            if (!core::alloc_mapped_or_vram(embd_bytes, embd_it, "basalt qwen3_moe", "the token embedding", alloc_embd,
                                            embd, err))
                return false;
        }
        embd_ = embd.host;
        embd_dev_id_ = embd.device;
        plan_.add(embd_it);
        w.embd = static_cast<const uint16_t*>(embd.dev);

        if (!reserve_block(gg, 0, g.n_layers, err)) return false;

        w.out_norm = floats(gg, "output_norm.weight", H, err);
        if (!w.out_norm) return false;
        if (tensors_.find("output.weight") != tensors_.end()) {
            if (!linear(gg, "output", g.n_vocab, H, w.head, err)) return false;
        } else {
            w.head.type = kTypeBf16;
            w.head.rows = g.n_vocab;
            w.head.cols = H;
            w.head.w = w.embd;
        }

        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L;
            if (!layer(gg, g, il, L, err)) return false;
            w.layers.push_back(L);
        }

        size_t free_b = 0, total_b = 0;
        core::gpu_mem_info(&free_b, &total_b);
        const uint64_t full_s = dense::session_bytes(g, o.max_context, false, o.kv_format(), o.kv_resident, 0, 0);
        const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                                (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
        const uint64_t reserve = (uint64_t) vr.mib << 20;
        if (need_b + reserve + (512ull << 20) > free_b) {
            err = "qwen3_moe: " + std::to_string((long long) o.sessions) + " session(s) of " +
                  std::to_string((long long) o.max_context) + " cells need " +
                  std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --max-running";
            return false;
        }

        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        reads.append(plan_);
        return true;
    }

    bool plan_experts(const std::string& path, const dense::Geometry& g, std::string& err) {
        core::ModelFile file;
        core::ModelSources srcs;
        if (!file.open(path, err)) return false;
        core::model_sources(file, srcs);
        layer_bytes_ = (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff) * (uint64_t) g.moe_experts;
        const uint64_t main_bytes = layer_bytes_ * (uint64_t) g.n_layers;
        if (srcs.experts.bytes != main_bytes) {
            err = "qwen3_moe: the pack's experts are " + std::to_string((unsigned long long) srcs.experts.bytes) +
                  " bytes, the model needs " + std::to_string((unsigned long long) main_bytes);
            return false;
        }
        if (cudaMalloc((void**) &experts_dev_, main_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "qwen3_moe: out of device memory for " + std::to_string((unsigned long long) (main_bytes >> 20)) +
                  " MiB of experts";
            return false;
        }
        core::LoadItem it;
        it.file = plan_file_;
        it.off = srcs.experts.offset;
        it.bytes = srcs.experts.bytes;
        it.dev = experts_dev_;
        cudaGetDevice(&it.device);
        plan_.add(it);
        return true;
    }

    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd, AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        const std::string p = "blk." + std::to_string(il) + ".";
        L.kind = dense::Mixer::Attention;
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "ffn_norm.weight", H, err);
        if (!L.attn_norm || !L.ffn_norm) return false;
        if (!linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err))
            return false;
        L.q_norm = floats_opt(gg, p + "attn_q_norm.weight", g.head_dim, err);
        if (!err.empty()) return false;
        L.k_norm = floats_opt(gg, p + "attn_k_norm.weight", g.head_dim, err);
        if (!err.empty()) return false;
        L.q_bias = floats_opt(gg, p + "attn_q.bias", AQ, err);
        if (!err.empty()) return false;
        L.k_bias = floats_opt(gg, p + "attn_k.bias", KV, err);
        if (!err.empty()) return false;
        L.v_bias = floats_opt(gg, p + "attn_v.bias", KV, err);
        if (!err.empty()) return false;
        L.o_bias = floats_opt(gg, p + "attn_output.bias", H, err);
        if (!err.empty()) return false;

        if (!linear(gg, p + "ffn_gate_shexp", g.n_ff, H, L.gate, err) ||
            !linear(gg, p + "ffn_up_shexp", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down_shexp", H, g.n_ff, L.down, err))
            return false;
        L.router = bf16_concat(gg, p + "ffn_gate_inp.weight", (int64_t) g.moe_experts * H,
                               p + "ffn_gate_inp_shexp.weight", H, err);
        L.experts = experts_dev_ + (uint64_t) il * layer_bytes_;
        return L.router != nullptr;
    }

    const TensorInfo* need(const GgufFile&, const std::string& name, int type, int64_t elems, std::string& err) {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "qwen3_moe: missing tensor " + name;
            return nullptr;
        }
        const TensorInfo* t = &it->second;
        if ((int) t->type != type || (int64_t) t->elements() != elems) {
            err = "qwen3_moe: " + name + " is not the expected type and size";
            return nullptr;
        }
        return t;
    }

    bool reserve_block(const GgufFile& gg, int lo, int hi, std::string& err) {
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors())
            if (on_card(t.name, lo, hi)) bytes += weight_bytes(t);
        int dev = 0;
        cudaGetDevice(&dev);
        Block& b = blocks_[dev];
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            blocks_.erase(dev);
            err = "qwen3_moe: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) +
                  " MiB of weights on CUDA" + std::to_string(dev);
            return false;
        }
        b.size = bytes;
        return true;
    }

    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        int dev = 0;
        cudaGetDevice(&dev);
        const auto it = blocks_.find(dev);
        const uint64_t need_b = (bytes + 255) & ~(uint64_t) 255;
        if (it == blocks_.end() || it->second.used + need_b > it->second.size) {
            err = "qwen3_moe: " + name + " does not fit the weights block on CUDA" + std::to_string(dev);
            return nullptr;
        }
        void* d = it->second.base + it->second.used;
        it->second.used += need_b;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        void* d = take(tensor_payload_bytes(t), t.name, err);
        if (!d) return nullptr;
        core::LoadItem it;
        it.file = plan_file_;
        it.off = gg.data_start() + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = d;
        cudaGetDevice(&it.device);
        plan_.add(it);
        return d;
    }

    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
        return t ? (const float*) upload(gg, *t, err) : nullptr;
    }

    const float* floats_opt(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        if (tensors_.find(name) == tensors_.end()) return nullptr;
        return floats(gg, name, elems, err);
    }

    const uint16_t* bf16_concat(const GgufFile& gg, const std::string& a, int64_t ea,
                                const std::string& b, int64_t eb, std::string& err) {
        const TensorInfo* ta = need(gg, a, kTypeBf16, ea, err);
        const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, eb, err) : nullptr;
        if (!tb) return nullptr;
        const uint64_t ba = tensor_payload_bytes(*ta), bb = tensor_payload_bytes(*tb);
        uint8_t* d = (uint8_t*) take(ba + bb, a, err);
        if (!d) return nullptr;
        int dev = 0;
        cudaGetDevice(&dev);
        core::LoadItem ia{plan_file_, gg.data_start() + ta->offset, ba, d, dev};
        core::LoadItem ib{plan_file_, gg.data_start() + tb->offset, bb, d + ba, dev};
        plan_.add(ia);
        plan_.add(ib);
        return (const uint16_t*) d;
    }

    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        auto it = tensors_.find(base + ".weight");
        if (it == tensors_.end()) {
            err = "qwen3_moe: the pack has no " + base + ".weight";
            return false;
        }
        const int type = (int) it->second.type;
        if (type == kTypeBf16 && base != "output") {
            err = "qwen3_moe: " + base + ".weight is BF16; only output.weight supports BF16";
            return false;
        }
        if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
        const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
        if (!t || (int64_t) t->shape[0] != cols) {
            if (err.empty()) err = "qwen3_moe: " + base + ".weight has the wrong shape";
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload(gg, *t, err);
        if (!l.w) return false;
        if (type == kTypeNvfp4Planes || type == kTypeF8) {
            auto sc = tensors_.find(base + ".scale");
            if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows &&
                rows > 1) {
                l.row_scales = floats(gg, base + ".scale", rows, err);
                return l.row_scales != nullptr;
            }
            l.scale = floats(gg, base + ".scale", 1, err);
            if (!l.scale) return false;
        }
        return true;
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;
    uint8_t* experts_dev_ = nullptr;
    uint64_t layer_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_dev_id_ = -1;
    core::LoadPlan plan_;
    int plan_file_ = 0;
};

class Adapter final : public model::ModelAdapter {
  public:
    explicit Adapter(std::string arch) : arch_(std::move(arch)) {}
    const char* arch() const override { return arch_.c_str(); }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    std::vector<PreTokenizer> pretokenizers() const override {
        return {
            {"qwen35", program::tokenizer::pretok_qwen35},
            {"qwen2", program::tokenizer::pretok_qwen35},
            {"llama3", program::tokenizer::pretok_qwen35},
            {"llama-bpe", program::tokenizer::pretok_qwen35},
            {"smollm", program::tokenizer::pretok_qwen35},
            {"tekken", program::tokenizer::pretok_qwen35},
            {"phi4", program::tokenizer::pretok_qwen35},
            {"o200k_harmony", program::tokenizer::pretok_qwen35},
        };
    }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_pool && o.kv_resident == 0; }
    bool reads_beside(const program::CommonOptions&) const override { return true; }
    program::GpuModes gpu_modes() const override { return {}; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (model::parse_rope_flag(a, args, o.rope)) {}
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else return false;
        return true;
    }

    int planned_spec(const program::CommonOptions&) const override { return 0; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8" && o.kv != "nvfp4" && o.kv != "k8v5") {
            basalt::log::error("basalt qwen3_moe", "--kv %s: fp16 (the default), int8, nvfp4 or k8v5", o.kv.c_str());
            return 2;
        }
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            basalt::log::error("basalt qwen3_moe", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt qwen3_moe")) return code;
        if (o.kv_resident < 0) {
            basalt::log::error("basalt qwen3_moe", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        o.spec = 0;
        return std::nullopt;
    }

  private:
    std::string arch_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    for (const char* alias : {"qwen3moe", "gpt_oss", "gpt-oss", "mixtral"}) {
        if (!model::find_adapter(alias)) model::register_adapter(std::make_unique<Adapter>(alias));
    }
    return std::make_unique<Adapter>("qwen3_moe");
}

}  // namespace basalt::models::qwen3_moe
