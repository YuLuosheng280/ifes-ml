#include "physics/material.hpp"
#include "physics/af_point.hpp"
#include <stdexcept>

/**
 * @file legacy_af.cpp
 * @brief LegacyAF 的 CPU 端实现，调用 af_point.hpp 并将状态码转换为 C++ 异常。
 */
namespace softwall {
using namespace jc03;
double LegacyAF::bulk(double t) { return af::bulk(t); }
double LegacyAF::log_thermal_stretch(double t) const { return af::log_thermal_stretch(t,reference); }
History LegacyAF::initial() const {
    History h;
    h.temperature=h.expansion_temperature=reference;
    return h;
}
Matrix LegacyAF::cauchy(const History& h) const {
    return af::young(h.temperature)/(1+af::nu)*h.elastic_dev + bulk(h.temperature)*
        (std::log(h.F.determinant())-3*log_thermal_stretch(h.expansion_temperature))*Matrix::Identity();
}
Response LegacyAF::evaluate(const History& old,const Input& x,History& trial,Tangent* tangent) const {
    Response result;
    const auto status=tangent ? af::point<true>(old,x,reference,trial,result,tangent)
                              : af::point<false>(old,x,reference,trial,result,nullptr);
    if(status==af::Status::invalid_kinematics) throw std::domain_error("Invalid AF midpoint kinematics");
    if(status==af::Status::return_mapping_failed) throw std::domain_error("AF return mapping failed");
    return result;
}
}
