// src/models/nemotron_h/model.hpp - Nemotron-H / Nemotron-3 model and adapter interface.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemotron_h/pack.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotron_h {

class NemotronHModel final : public model::LoadedModel {
public:
    NemotronHModel();
    ~NemotronHModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }

private:
    Pack pack_;
    model::ModelDesc desc_;
    int64_t ctx_ = 0;
};

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::nemotron_h
