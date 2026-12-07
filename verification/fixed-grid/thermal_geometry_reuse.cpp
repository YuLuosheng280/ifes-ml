#include "fem/heat_element.hpp"
#include "fem/mean_dilatation.hpp"
#include "physics/jc03_thermal.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

/**
 * @file thermal_geometry_reuse.cpp
 * @brief 验证热学复用力学物理 F^{-1} 与 det(F) 恢复当前构形积分规则及热单元装配的等价性。
 */
using namespace softwall;

int main() {
    const Corners ref{{{0., 0., 0.}, {1.2, 0., 0.}, {0., 0.8, 0.}, {1.2, 0.8, 0.},
                       {0., 0., 1.0}, {1.2, 0., 1.0}, {0., 0.8, 1.0}, {1.2, 0.8, 1.0}}};
    const Corners disp{{{0.00, 0.00, 0.00}, {0.03, 0.01, -0.01}, {-0.01, 0.02, 0.01}, {0.04, 0.03, 0.00},
                        {0.01, -0.01, 0.02}, {0.05, 0.02, 0.01}, {0.00, 0.04, 0.03}, {0.06, 0.05, 0.02}}};
    Corners cur = ref;
    for (int a = 0; a < 8; ++a)
        for (int d = 0; d < 3; ++d) cur[a][d] += disp[a][d];

    const auto ref_rule = volume_rule(ref);
    const auto direct_rule = volume_rule(cur);
    const MeanDilatation mixed(ref_rule, deformation_gradients(ref_rule, disp));
    const auto reused_rule = mixed.current_rule(ref_rule);

    double max_weight_rel = 0, max_grad_diff = 0;
    for (int q = 0; q < 8; ++q) {
        max_weight_rel = std::max(max_weight_rel,
            std::abs(direct_rule[q].weight - reused_rule[q].weight) / direct_rule[q].weight);
        for (int a = 0; a < 8; ++a)
            for (int d = 0; d < 3; ++d)
                max_grad_diff = std::max(max_grad_diff,
                    std::abs(direct_rule[q].gradient[a][d] - reused_rule[q].gradient[a][d]));
    }

    const Temperature vertex_w{0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12};
    const Temperature temp{200., 215., 205., 225., 260., 280., 270., 295.};
    const Temperature prev{180., 185., 182., 190., 210., 220., 215., 230.};
    const Temperature power{1.5e4, 1.6e4, 1.4e4, 1.7e4, 2.0e4, 2.1e4, 1.9e4, 2.2e4};
    const Temperature ext{0., 0., 0., 0., 50., 55., 52., 58.};
    const Temperature film{0., 0., 0., 0., -2., -2.2, -2.1, -2.3};
    const Temperature film_diag{0., 0., 0., 0., 0.01, 0.01, 0.01, 0.01};

    Temperature rhs_direct{}, rhs_reused{};
    ConductivityMatrix k_direct{}, k_reused{};
    std::array<double, 5> e_direct{}, e_reused{};
    heat_element(direct_rule, ref_rule, temp, prev, vertex_w, power, ext, film, film_diag, 1e-6, true,
                 jc03::ThermalLaw{}, rhs_direct, &k_direct, e_direct);
    heat_element(reused_rule, ref_rule, temp, prev, vertex_w, power, ext, film, film_diag, 1e-6, true,
                 jc03::ThermalLaw{}, rhs_reused, &k_reused, e_reused);

    double rhs_diff = 0, rhs_ref = 0, mat_diff = 0, mat_ref = 0;
    for (int a = 0; a < 8; ++a) {
        rhs_ref = std::max(rhs_ref, std::abs(rhs_direct[a]));
        rhs_diff = std::max(rhs_diff, std::abs(rhs_direct[a] - rhs_reused[a]));
        for (int b = 0; b < 8; ++b) {
            mat_ref = std::max(mat_ref, std::abs(k_direct[a][b]));
            mat_diff = std::max(mat_diff, std::abs(k_direct[a][b] - k_reused[a][b]));
        }
    }
    if (!(max_weight_rel < 1e-13 && max_grad_diff < 1e-13 &&
          rhs_diff <= 1e-13 * rhs_ref && mat_diff <= 1e-13 * mat_ref)) {
        std::cerr << "Thermal geometry reuse mismatch: w_rel=" << max_weight_rel
                  << " grad=" << max_grad_diff << " rhs=" << rhs_diff << " mat=" << mat_diff << "\n";
        return 1;
    }
    std::cout << "PASS weight_rel=" << max_weight_rel << " grad_diff=" << max_grad_diff
              << " rhs_rel=" << (rhs_diff / rhs_ref) << " mat_rel=" << (mat_diff / mat_ref) << "\n";
    return 0;
}
