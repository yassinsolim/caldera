// src/models/registry_table.cpp - the one list of every supported model: its name, architecture and shape fingerprint (see
// basalt/program/model_registry.hpp for what matches against it). It names every model whether or not the build has it, so a
// build with one model still reads another's pack the same way.
#include "basalt/models/builtin.hpp"
#include "basalt/program/model_registry.hpp"

#include <cstddef>

namespace basalt::models {

namespace {

using program::ModelShape;

// registry:begin
// One entry per supported model: the shape is the release's, as its adapter and loader check it. GLM-5.3-Flash's block count
// includes its next-n drafter, and a pack converted from the release's GGUF keeps that file's architecture name (glm5-next).
const ModelShape kShapes[] = {
    {"Qwen4-35B-A3B", "qwen4exp", "qwen4exp", 40, 2048, 256, "", nullptr},
    {"Qwen3.8-Flash-Next", "qwen4exp", "qwen4exp", 48, 2560, 512, "", nullptr},
    {"Qwen3.6-35B-A3B", "qwen35moe", "qwen35moe", 40, 2048, 256, "", nullptr},
    {"Qwen3.8-27B", "qwen35", "qwen35", 64, 5120, 0, "", nullptr},
    {"Gemma-4-26B-A4B", "gemma4", "gemma4", 30, 2816, 128, "", nullptr},
    {"Gemma-4-31B", "gemma4", "gemma4", 60, 5376, 0, "", nullptr},
    {"Gemma-4-12B", "gemma4", "gemma4", 48, 3840, 0, "", nullptr},
    {"Inkling-2-Mini", "inkling2", "inkling2", 24, 2304, 128, "", nullptr},
    {"DeepSeek-V4.1-Flash", "deepseek41", "deepseek41", 40, 5120, 384, "fp8", nullptr},
    {"Hy4-flash", "hy4flash", "hy_v4_flash", 42, 3072, 512, "", nullptr},
    {"ERNIE-5.5-Flash", "ernie55", "ernie55", 43, 4096, 512, "fp8", nullptr},
    {"GLM-5.3-Flash", "glm5next", "glm5-next", 46, 4096, 288, "", "glm5-next"},
    {"Mistral-5-Nano", "mistral5", "mistral5", 72, 3072, 512, "", nullptr},
    {"Muse-Glimmer-1.5-30B", "museglimmer", "museglimmer", 52, 6656, 0, "", nullptr},
    {"Llama-3.1-8B", "llama_qwen3", "llama", 32, 4096, 0, "", nullptr},
    {"Qwen3-8B", "llama_qwen3", "qwen3", 36, 4096, 0, "", nullptr},
    {"Qwen2.5-7B", "llama_qwen3", "qwen2", 28, 3584, 0, "", nullptr},
    {"Phi-4-14B", "llama_qwen3", "phi3", 40, 5120, 0, "", nullptr},
    {"Mistral-7B", "llama_qwen3", "mistral", 32, 4096, 0, "", nullptr},
    {"Nemotron-H", "nemotron_h", "nemotron_h", 52, 4096, 128, "", nullptr},
    {"Qwen3-30B-A3B", "qwen3_moe", "qwen3_moe", 48, 2048, 128, "", "qwen3moe"},
    {"Qwen3-235B-A22B", "qwen3_moe", "qwen3_moe", 94, 4096, 128, "", "qwen3moe"},
    {"GPT-OSS-20B", "qwen3_moe", "gpt_oss", 24, 2880, 32, "", "gpt-oss"},
    {"GPT-OSS-120B", "qwen3_moe", "gpt_oss", 36, 2880, 128, "", "gpt-oss"},
    {"Mixtral-8x7B", "qwen3_moe", "mixtral", 32, 4096, 8, "", nullptr},
};
// registry:end

}  // namespace

void register_model_table() { program::register_model_shapes(kShapes, sizeof(kShapes) / sizeof(kShapes[0])); }

}  // namespace basalt::models
