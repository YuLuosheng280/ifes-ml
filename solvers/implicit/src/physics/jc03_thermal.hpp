#pragma once
#include <Eigen/Core>
#include <algorithm>

/**
 * @file jc03_thermal.hpp
 * @brief JC03 材料配套的随温度变化热物性（比热容与热导率及其温度导数），CPU/CUDA 共用。
 */
namespace softwall::jc03 {
struct ThermalLaw {
    EIGEN_DEVICE_FUNC static double capacity(double t) {
        return 8.2e-9*(356e6+204e6*std::clamp((t-25.)/875.,0.,1.));
    }
    EIGEN_DEVICE_FUNC static double capacity_derivative(double t) {
        return t>25 && t<900 ? 8.2e-9*204e6/875. : 0.;
    }
    EIGEN_DEVICE_FUNC static double conductivity(double t) {
        return 12.+13.*std::clamp((t-25.)/875.,0.,1.);
    }
    EIGEN_DEVICE_FUNC static double conductivity_derivative(double t) {
        return t>25 && t<900 ? 13./875. : 0.;
    }
};
}
