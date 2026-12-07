#pragma once
#include "linalg/boundary.hpp"

/**
 * @file heat_control.hpp
 * @brief 热学增量收敛判据（残差范数、步长修正、能量收支平衡与舍入误差底噪检查）。
 */
namespace softwall {
struct HeatCheck {
    double norm,target,correction,increment,dt,balance,energy_error,free_count,tolerance;
    int status(Mat jacobian,Vec temperature,Vec residual,const std::vector<Prescribed>& fixed,Vec device_mask=nullptr) const;
};
std::array<double,3> cuda_roundoff(Mat,Vec temperature,Vec rhs,Vec mask);
}

