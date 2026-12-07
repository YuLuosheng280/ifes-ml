#include "execution/material_batch.hpp"
#include <exception>
#include <stdexcept>

/**
 * @file material_batch.cpp
 * @brief CPU 端材料积分点批循环（OpenMP 并行），支持增量接受与拒步回滚。
 */
namespace softwall {
MaterialBatch::MaterialBatch(size_t count,SolidMaterial model)
    : material(model),start(count,model.initial()),next(count),output(count) {}
void MaterialBatch::evaluate(const std::vector<jc03::Input>& inputs,bool with_tangent) {
    valid=false;
    if(inputs.size()!=start.size()) throw std::invalid_argument("Material point count mismatch");
    stiffness.resize(with_tangent ? start.size() : 0);
    std::exception_ptr failure;
    const auto count=static_cast<std::ptrdiff_t>(start.size());
    #pragma omp parallel for schedule(static)
    for(std::ptrdiff_t i=0;i<count;++i) {
        try {
            output[i]=material.evaluate(start[i],inputs[i],next[i],with_tangent ? &stiffness[i] : nullptr);
        } catch(...) {
            #pragma omp critical(softwall_material_error)
            { if(!failure) failure=std::current_exception(); }
        }
    }
    if(failure) std::rethrow_exception(failure);
    valid=true;
}
void MaterialBatch::accept() {
    if(!valid) throw std::logic_error("No completed material trial to accept");
    start.swap(next);
    valid=false;
}
void MaterialBatch::restore(std::vector<jc03::History> committed) {
    if(committed.size()!=start.size()) throw std::invalid_argument("Checkpoint material layout mismatch");
    start.swap(committed);
    valid=false;
}
void MaterialBatch::reject() { valid=false; }
}
