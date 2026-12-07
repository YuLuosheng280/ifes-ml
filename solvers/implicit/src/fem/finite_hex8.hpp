#pragma once
#include "fem/hex8.hpp"
#include "physics/jc03.hpp"

/**
 * @file finite_hex8.hpp
 * @brief 有限变形 Hex8 单元运动学：变形梯度 F、内力及一致切线刚度矩阵组装（CPU/CUDA 共用）。
 */
namespace softwall {
EIGEN_DEVICE_FUNC inline std::array<jc03::Matrix,8> deformation_gradients(const std::array<VolumePoint,8>& rule,
                                                 const Corners& displacement) {
    std::array<jc03::Matrix,8> F;
    for(unsigned q=0;q<8;++q) {
        F[q].setIdentity();
        for(unsigned a=0;a<8;++a) for(unsigned i=0;i<3;++i) for(unsigned j=0;j<3;++j)
            F[q](i,j)+=displacement[a][i]*rule[q].gradient[a][j];
    }
    return F;
}
// Each pointer refers to eight contiguous quadrature points in rule order.
Corners reference_internal_force(const std::array<VolumePoint,8>& rule,const jc03::Response* points);
StiffnessMatrix reference_material_tangent(const std::array<VolumePoint,8>& rule,const jc03::Tangent* tangents);
}
