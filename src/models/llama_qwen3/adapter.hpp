// src/models/llama_qwen3/adapter.hpp - generic dense GQA transformer adapter (Llama-3, Qwen3, Qwen2.5, Mistral, Phi-4).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::llama_qwen3 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::llama_qwen3
