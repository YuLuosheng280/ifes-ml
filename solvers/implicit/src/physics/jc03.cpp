#include "physics/jc03_point.hpp"
#include <stdexcept>

/**
 * @file jc03.cpp
 * @brief JC03::Material 的 CPU 端实现，负责将积分点状态码转换为 C++ 异常。
 */
namespace softwall::jc03 {
History Material::initial() const {
    History h;
    h.temperature=h.expansion_temperature=reference;
    return h;
}
Matrix Material::cauchy(const History& h) const { return stress(h,reference); }
Response Material::evaluate(const History& start,const Input& in,History& trial,Tangent* tangent) const {
    Response response;
    const auto status=tangent ? point<true>(start,in,reference,trial,response,tangent)
                              : point<false>(start,in,reference,trial,response,nullptr);
    switch(status) {
    case Status::kinematics: throw std::domain_error("JC03 deformation outside kinematic domain");
    case Status::temperature: throw std::domain_error("JC03 temperature or time outside pre-damage domain");
    case Status::stretch: throw std::domain_error("JC03 left stretch is not positive definite");
    case Status::damage: throw std::domain_error("JC03 damage threshold reached");
    case Status::radial_return: throw std::runtime_error("JC03 radial return did not converge");
    case Status::ok: return response;
    }
    throw std::logic_error("Invalid JC03 integration status");
}
}
