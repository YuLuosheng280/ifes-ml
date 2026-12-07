#pragma once
#include <Eigen/Core>
#include <algorithm>

/**
 * @file legacy_af_thermal.hpp
 * @brief Legacy AF 材料（42CrMo 等钢材）随温度变化的比热容与热导率定义（CPU/CUDA 共用）。
 */
namespace softwall::legacy_af {

/**
 * @brief Legacy AF 材料（如 42CrMo 等钢材）配套的随温度变化热物性定律（CPU/CUDA 共用）。
 *
 * 物理单位约定：长度 mm、时间 s、质量 tonne（密度 7.804e-9 t/mm^3）、温度 °C、能量 mJ。
 */
struct ThermalLaw {
    /// 体积比热容 (rho * c_p) 对温度的导数，用于热学切线矩阵组装。
    EIGEN_DEVICE_FUNC static double capacity_derivative(double T) {
        return T > 0 && T < 1200 ? 7.804e-9 * (1.40e9 - 2.48e8) / 1200 : 0.;
    }
    /// 热导率 k 对温度的导数，用于热学切线矩阵组装。
    EIGEN_DEVICE_FUNC static double conductivity_derivative(double T) {
        return T > 0 && T < 1200 ? (29.2 - 8.7) / 1200 : 0.;
    }
    /// 体积比热容 (rho * c_p)，在 [0, 1200] °C 区间线性插值。
    EIGEN_DEVICE_FUNC static double capacity(double temp) {
        return 7.804e-9 * (2.48e8 + (1.40e9 - 2.48e8) * std::clamp(temp / 1200., 0., 1.));
    }
    /// 热导率 k，在 [0, 1200] °C 区间线性插值。
    EIGEN_DEVICE_FUNC static double conductivity(double temp) {
        return 8.7 + (29.2 - 8.7) * std::clamp(temp / 1200., 0., 1.);
    }
};

}
