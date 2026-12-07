#include "fem/mean_dilatation.hpp"
#include <stdexcept>

/**
 * @file mean_dilatation.cpp
 * @brief F-bar（MeanDilatation）混合单元构造函数的 CPU 端异常检查包装。
 */
namespace softwall {
MeanDilatation::MeanDilatation(const std::array<VolumePoint,8>& rule,const std::array<Matrix,8>& F) {
    if(!project(rule,F)) throw std::domain_error("Invalid physical Hex8 Jacobian");
}
}
