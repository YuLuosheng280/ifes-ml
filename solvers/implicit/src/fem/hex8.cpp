#include "fem/hex8_mapping.hpp"
#include <cmath>
#include <stdexcept>

/**
 * @file hex8.cpp
 * @brief Hex8 单元体积/面积求积与牵引面载荷积分的 CPU 端入口（出错时抛出异常）。
 */
namespace softwall {
using hex8::cross;
using hex8::dot;
std::array<VolumePoint,8> volume_rule(const Corners& x,double abscissa) {
    std::array<VolumePoint,8> rule;
    if(!hex8::volume(x,abscissa,rule)) throw std::domain_error("Hex8 has a nonpositive quadrature Jacobian");
    return rule;
}

Corners face_load(const Corners& x, unsigned face, const Point& traction) {
    return integrate_traction(x,face,[&](const Point&){return traction;});
}
Corners integrate_traction(const Corners& x,unsigned face,const std::function<Point(const Point&)>& value) {
    if (face>=6) throw std::out_of_range("Hex8 face");
    return hex8::traction(x,face,value);
}

Tensor ElasticMaterial::stress(const Tensor& grad) const {
    Tensor sigma{};
    const double trace=grad[0][0]+grad[1][1]+grad[2][2];
    for (unsigned i=0; i<3; ++i)
        for (unsigned j=0; j<3; ++j)
            sigma[i][j]=mu*(grad[i][j]+grad[j][i])+(i==j ? lambda*trace : 0);
    return sigma;
}

Corners internal_force(const std::array<VolumePoint,8>& rule, ElasticMaterial material,
                       const Corners& displacement) {
    Corners force{};
    for (const auto& p : rule) {
        Tensor grad{};
        for (unsigned a=0; a<8; ++a)
            for (unsigned i=0; i<3; ++i)
                for (unsigned j=0; j<3; ++j) grad[i][j]+=displacement[a][i]*p.gradient[a][j];
        const auto sigma=material.stress(grad);
        for (unsigned a=0; a<8; ++a)
            for (unsigned i=0; i<3; ++i) force[a][i]+=p.weight*dot(sigma[i],p.gradient[a]);
    }
    return force;
}

StiffnessMatrix elastic_tangent(const std::array<VolumePoint,8>& rule, ElasticMaterial mat) {
    StiffnessMatrix k{};
    for (const auto& p : rule)
        for (unsigned a=0; a<8; ++a)
            for (unsigned b=0; b<8; ++b) {
                const auto& g=p.gradient[a];
                const auto& h=p.gradient[b];
                const double product=dot(g,h);
                for (unsigned i=0; i<3; ++i)
                    for (unsigned j=0; j<3; ++j)
                        k[3*a+i][3*b+j]+=p.weight*(mat.lambda*g[i]*h[j]+
                            mat.mu*(g[j]*h[i]+(i==j ? product : 0)));
            }
    return k;
}

Temperature conduction(const std::array<VolumePoint,8>& rule, double k, const Temperature& t) {
    Temperature internal{};
    for (const auto& p : rule) {
        Point grad{};
        for (unsigned a=0; a<8; ++a)
            for (unsigned j=0; j<3; ++j) grad[j]+=p.gradient[a][j]*t[a];
        for (unsigned a=0; a<8; ++a) internal[a]+=p.weight*k*dot(grad,p.gradient[a]);
    }
    return internal;
}

ConductivityMatrix conductivity_matrix(const std::array<VolumePoint,8>& rule, double k) {
    ConductivityMatrix matrix{};
    for (const auto& p : rule)
        for (unsigned a=0; a<8; ++a)
            for (unsigned b=0; b<8; ++b)
                matrix[a][b]+=p.weight*k*dot(p.gradient[a],p.gradient[b]);
    return matrix;
}
}
