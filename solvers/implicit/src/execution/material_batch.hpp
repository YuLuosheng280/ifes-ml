#pragma once
#include "physics/material.hpp"
#include <vector>

/**
 * @file material_batch.hpp
 * @brief CPU 端材料积分点批处理器：管理已提交历史（start）、试算历史（next）与增量接受/回滚。
 */
namespace softwall {
class MaterialBatch {
public:
    MaterialBatch(size_t count,SolidMaterial material);
    void evaluate(const std::vector<jc03::Input>& inputs,bool with_tangent);
    void accept();
    void restore(std::vector<jc03::History> committed);
    void reject();
    bool uses_legacy_af() const {return material.legacy_af()!=nullptr;}
    const auto& accepted() const { return start; }
    const auto& trials() const { return next; }
    const auto& responses() const { return output; }
    const auto& tangents() const { return stiffness; }
private:
    SolidMaterial material;
    std::vector<jc03::History> start,next;
    std::vector<jc03::Response> output;
    std::vector<jc03::Tangent> stiffness;
    bool valid=false;
};
}
