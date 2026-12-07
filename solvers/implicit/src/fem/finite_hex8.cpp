#include "fem/finite_hex8.hpp"

/**
 * @file finite_hex8.cpp
 * @brief 有限变形 Hex8 单元内力与一致切线矩阵的 CPU 端组装实现。
 */
namespace softwall {
Corners reference_internal_force(const std::array<VolumePoint,8>& rule,const jc03::Response* points) {
    Corners force{};
    for(unsigned q=0;q<8;++q) for(unsigned a=0;a<8;++a)
        for(unsigned i=0;i<3;++i) for(unsigned j=0;j<3;++j)
            force[a][i]+=rule[q].weight*points[q].piola(i,j)*rule[q].gradient[a][j];
    return force;
}
StiffnessMatrix reference_material_tangent(const std::array<VolumePoint,8>& rule,const jc03::Tangent* tangents) {
    StiffnessMatrix matrix{};
    for(unsigned q=0;q<8;++q) for(unsigned a=0;a<8;++a) for(unsigned b=0;b<8;++b)
        for(unsigned i=0;i<3;++i) for(unsigned k=0;k<3;++k)
            for(unsigned j=0;j<3;++j) for(unsigned l=0;l<3;++l)
                matrix[3*a+i][3*b+k]+=rule[q].weight*rule[q].gradient[a][j]*
                    tangents[q](3*i+j,3*k+l)*rule[q].gradient[b][l];
    return matrix;
}
}
