// src/models/nemotron_h/model.cpp - Nemotron-H / Nemotron-3 model loader and ModelAdapter registration.
#include "models/nemotron_h/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/nemotron_h/meta.hpp"

#include <algorithm>
#include <memory>
#include <string>

namespace basalt::models::nemotron_h {
namespace {

constexpr int64_t kDefaultContext = 32768;

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemotronHModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotron_h"}; }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think>";
        f.think_close = "</think>";
        return f;
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.fn_open = "<function=";
        f.fn_mid = ">";
        f.fn_close = "</function>";
        f.param_open = "<parameter=";
        f.param_mid_text = ">";
        f.param_mid_value = ">";
        f.param_close = "</parameter>";
        f.trigger = "<tool_call>";
        return f;
    }

    int max_slots() const override { return 64; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }
    PreTokenizer pretokenizer() const override { return {"nemotron_h", nullptr, false}; }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}}; }

    model::TokenNames token_names() const override { return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "", ""}; }
};

}  // namespace

NemotronHModel::NemotronHModel() = default;
NemotronHModel::~NemotronHModel() = default;

model::Result NemotronHModel::plan(const model::LoadRequest& req, core::LoadPlan&,
                                   std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "nemotron_h: no model path"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, err};
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_ff_shared > 0 ? 1 : 0;
    desc_.context_length = g.context_length;
    ctx_ = req.max_context > 0 ? std::min(req.max_context, g.context_length)
                               : std::min(kDefaultContext, g.context_length > 0 ? g.context_length : kDefaultContext);
    return {};
}

model::Result NemotronHModel::attach(const model::LoadRequest&,
                                     std::vector<std::unique_ptr<model::ModelSession>>&) {
    return {model::Status::NotImplemented, "nemotron_h: runtime session forward is not wired yet"};
}

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::nemotron_h
