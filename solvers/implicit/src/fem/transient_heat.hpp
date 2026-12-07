#pragma once
#include "fem/hex8.hpp"

/**
 * @file transient_heat.hpp
 * @brief 瞬态热传导 Hex8 单元（向后欧拉、参考体积热容/内热源、当前构形热导率）接口。
 */
namespace softwall {
// Backward Euler. Capacity and volumetric power are per reference volume.
// Conductivity is spatial, evaluated on the current trial geometry.
void transient_heat(const std::array<VolumePoint,8>& reference,
                    const std::array<VolumePoint,8>& current,
                    const Temperature& start, const Temperature& reference_capacity,
                    const Temperature& conductivity, const Temperature& reference_power,
                    double dt, Temperature& load, ConductivityMatrix* matrix, bool lump_capacity=false);
}
