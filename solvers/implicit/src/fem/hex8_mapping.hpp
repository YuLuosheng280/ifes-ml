#pragma once
#include "fem/hex8.hpp"
#include <Eigen/Core>
#include <cmath>

/**
 * @file hex8_mapping.hpp
 * @brief Hex8 单元等参映射、8 点高斯积分规则、雅可比导数及面载荷积分（CPU/CUDA 共用）。
 */
namespace softwall::hex8 {
constexpr double gauss = 0.57735026918962576451;

EIGEN_DEVICE_FUNC inline int sign(unsigned corner, unsigned axis) { return (corner & (1u << axis)) ? 1 : -1; }
EIGEN_DEVICE_FUNC inline double dot(const Point& a, const Point& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
EIGEN_DEVICE_FUNC inline Point cross(const Point& a, const Point& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
struct Mapping {
    Temperature shape{};
    Corners derivative{};
    Tensor axes{};  // Physical tangent for each reference coordinate.
    EIGEN_DEVICE_FUNC Mapping(const Corners& x, const Point& xi) {
        for (unsigned a=0; a<8; ++a) {
            Point factor;
            for (unsigned j=0; j<3; ++j) factor[j]=(1+sign(a,j)*xi[j])/2;
            shape[a]=factor[0]*factor[1]*factor[2];
            for (unsigned j=0; j<3; ++j) {
                derivative[a][j]=0.5*sign(a,j)*factor[(j+1)%3]*factor[(j+2)%3];
                for (unsigned k=0; k<3; ++k) axes[j][k]+=derivative[a][j]*x[a][k];
            }
        }
    }
};
EIGEN_DEVICE_FUNC inline bool volume(const Corners& x,double abscissa,std::array<VolumePoint,8>& rule) {
    rule={};
    for (unsigned q=0; q<8; ++q) {
        Mapping m(x,{sign(q,0)*abscissa,sign(q,1)*abscissa,sign(q,2)*abscissa});
        Tensor dual{};
        for (unsigned j=0; j<3; ++j) dual[j]=cross(m.axes[(j+1)%3],m.axes[(j+2)%3]);
        auto& p=rule[q];
        p.weight=dot(m.axes[0],dual[0]);
        if (!(p.weight>0)) return false;
        p.shape=m.shape;
        for (unsigned a=0; a<8; ++a)
            for (unsigned i=0; i<3; ++i)
                for (unsigned j=0; j<3; ++j)
                    p.gradient[a][i]+=m.derivative[a][j]*dual[j][i]/p.weight;
    }
    return true;
}
template<class Load>
EIGEN_DEVICE_FUNC inline Corners traction(const Corners& x,unsigned face,Load value) {
    Corners load{};
    const unsigned normal=face/2, s=(normal+1)%3, t=(normal+2)%3;
    for (unsigned q=0; q<4; ++q) {
        Point xi{};
        xi[normal]=sign(face,0);
        xi[s]=sign(q,0)*gauss;
        xi[t]=sign(q,1)*gauss;
        Mapping m(x,xi);
        Point position{};
        for(unsigned a=0;a<8;++a) for(int i=0;i<3;++i) position[i]+=m.shape[a]*x[a][i];
        const auto traction=value(position);
        const Point area=cross(m.axes[s],m.axes[t]);
        const double weight=std::sqrt(dot(area,area));
        for (unsigned a=0; a<8; ++a)
            for (unsigned i=0; i<3; ++i) load[a][i]+=m.shape[a]*weight*traction[i];
    }
    return load;
}
}
