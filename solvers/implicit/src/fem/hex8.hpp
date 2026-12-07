#pragma once
#include <array>
#include <functional>

/**
 * @file hex8.hpp
 * @brief Hex8 六面体单元基础类型、形函数求值、体积分规则及面牵引积分接口。
 */
namespace softwall {
using Point = std::array<double,3>;
using Corners = std::array<Point,8>;
using Tensor = std::array<Point,3>;
using Temperature = std::array<double,8>;
using ConductivityMatrix = std::array<Temperature,8>;
using StiffnessMatrix = std::array<std::array<double,24>,24>;

struct VolumePoint {
    Temperature shape;
    Corners gradient;
    double weight;
};
struct ElasticMaterial {
    double lambda;
    double mu;
    Tensor stress(const Tensor& displacement_gradient) const;
};

std::array<VolumePoint,8> volume_rule(const Corners& geometry,double abscissa=0.57735026918962576451);
Corners face_load(const Corners& geometry, unsigned face, const Point& traction);
Corners integrate_traction(const Corners& geometry,unsigned face,const std::function<Point(const Point&)>& traction);
Temperature conduction(const std::array<VolumePoint,8>& rule, double conductivity,
                       const Temperature& temperature);
ConductivityMatrix conductivity_matrix(const std::array<VolumePoint,8>& rule, double conductivity);
Corners internal_force(const std::array<VolumePoint,8>& rule, ElasticMaterial material,
                       const Corners& displacement);
StiffnessMatrix elastic_tangent(const std::array<VolumePoint,8>& rule, ElasticMaterial material);
}
