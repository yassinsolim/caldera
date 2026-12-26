// src/models/qwen3_moe/adapter.hpp - generic sparse MoE transformer adapter (Qwen3-30B-A3B, Qwen3-235B-A22B, GPT-OSS, Mixtral).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::qwen3_moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::qwen3_moe
