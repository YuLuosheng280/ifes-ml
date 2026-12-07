#include "fem/transient_heat.hpp"
#include <numeric>
#include <stdexcept>

/**
 * @file transient_heat.cpp
 * @brief 瞬态热传导 Hex8 单元残差与热导率矩阵组装实现（向后欧拉）。
 */
namespace softwall {
void transient_heat(const std::array<VolumePoint,8>& reference,
                    const std::array<VolumePoint,8>& current,
                    const Temperature& start, const Temperature& reference_capacity,
                    const Temperature& conductivity, const Temperature& reference_power,
                    double dt, Temperature& load, ConductivityMatrix* matrix, bool lump_capacity) {
    if (!(dt>0)) throw std::invalid_argument("Heat increment requires positive dt");
    load = {};
    if (matrix) *matrix = {};
    for (int q=0; q<8; ++q) {
        const auto& r=reference[q];
        const auto& c=current[q];
        const double old=std::inner_product(r.shape.begin(), r.shape.end(), start.begin(), 0.0);
        const double storage=reference_capacity[q]*r.weight/dt;
        for (int a=0; a<8; ++a) {
            load[a]+=r.shape[a]*(storage*(lump_capacity?start[a]:old)+r.weight*reference_power[q]);
            if (!matrix) continue;
            for (int b=0; b<8; ++b) {
                const auto& g=c.gradient[a];
                const double grad=std::inner_product(g.begin(), g.end(), c.gradient[b].begin(), 0.0);
                const double mass=lump_capacity?(a==b?1.:0.):r.shape[b];
                (*matrix)[a][b]+=storage*r.shape[a]*mass+c.weight*conductivity[q]*grad;
            }
        }
    }
}
}
