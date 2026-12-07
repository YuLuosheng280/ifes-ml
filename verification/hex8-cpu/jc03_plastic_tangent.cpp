#include "physics/jc03_point.hpp"
#include <cmath>
#include <iostream>

/**
 * @file jc03_plastic_tangent.cpp
 * @brief 验证 JC03 塑性一致解析切线（含非共轴塑性、应变率下限两侧、屈服两侧及 complete_tangent 复用路径）与中心差分的一致性。
 */
using namespace softwall;

namespace {
int return_branch(const jc03::Input& in, const jc03::Response& result) {
    if (result.delta_peeq == 0) return 0;
    return result.delta_peeq / in.dt > .001 ? 2 : 1;
}
}

int main() {
    for (int test = 0; test < 6; ++test) {
        jc03::History start;
        start.peeq = test == 0 ? .23 : test == 1 ? .47 : .12;
        start.elastic_dev.diagonal() << .003, -.0015, -.0015;
        jc03::Input in;
        in.temperature = test == 0 ? 180. : test == 1 ? 920. : 405.;
        in.expansion_temperature = in.temperature - 15.;
        in.dt = test == 0 ? 1e-5 : test == 1 ? 2e-7 : .8;
        const double theta = (in.temperature - 25.) / 1331.;
        const double thermal = 1. - std::pow(theta, 1.2);
        const double target_dp = test == 0 ? .008 : test == 1 ? .021 : test == 2 ? .0007998 : test == 3 ? .0008002 : test == 4 ? 0. : 1e-9;
        const double q = 3 * jc03::shear * target_dp +
                         jc03::strength(start.peeq + target_dp, target_dp / in.dt, thermal) -
                         (test == 4 ? 5e-4 : 0.);
        const double axial = q / (3 * jc03::shear) - start.elastic_dev(0, 0);
        in.F = jc03::Matrix::Zero();
        in.F.diagonal() << std::exp(axial), std::exp(-.5 * axial), std::exp(-.5 * axial);
        if (test < 2) {
            in.F(0, 1) = .008;
            in.F(1, 2) = .004;
        }

        jc03::Tangent tangent, reused_tangent;
        jc03::History trial;
        jc03::Response base;
        int evaluations = 0;
        if (jc03::point<true>(start, in, 25., trial, base, &tangent, true, &evaluations) != jc03::Status::ok ||
            evaluations != 0) {
            std::cerr << "point<true> failed or used FD in case " << test << "\n";
            return 1;
        }
        if (jc03::complete_tangent(start, in, 25., trial, base, reused_tangent, true, &evaluations) != jc03::Status::ok ||
            evaluations != 0 || (tangent - reused_tangent).cwiseAbs().maxCoeff() > 1e-13) {
            std::cerr << "complete_tangent mismatch in case " << test << "\n";
            return 1;
        }

        const int expected = (test == 4 ? 0 : (test == 2 || test == 5 ? 1 : 2));
        if (return_branch(in, base) != expected) {
            std::cerr << "Unexpected branch in case " << test << "\n";
            return 1;
        }

        jc03::Matrix direction = jc03::Matrix::Zero();
        direction(0, 0) = test == 4 ? -1. : 1.;
        if (test < 2) {
            direction(1, 0) = .31;
            direction(1, 2) = -.45;
            direction(2, 2) = .24;
        }
        const double h = test < 2 ? 2e-6 : 4e-8;
        auto plus = in, other = in;
        plus.F += h * direction;
        other.F += (test < 4 ? -h : 2 * h) * direction;
        jc03::Response a, b;
        jc03::History scratch;
        if (jc03::integrate(start, plus, 25., scratch, a) != jc03::Status::ok ||
            jc03::integrate(start, other, 25., scratch, b) != jc03::Status::ok ||
            return_branch(plus, a) != expected || return_branch(other, b) != expected) {
            std::cerr << "Perturbed integration/branch mismatch in case " << test << "\n";
            return 1;
        }

        jc03::Matrix fd;
        if (test < 4) fd = (a.piola - b.piola) / (2 * h);
        else fd = (4 * (a.piola - base.piola) - (b.piola - base.piola)) / (2 * h);
        using Flat = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
        const Flat row_direction = direction;
        const Eigen::Matrix<double, 9, 1> action =
            tangent * Eigen::Map<const Eigen::Matrix<double, 9, 1>>(row_direction.data());
        const double error = (Eigen::Map<const Flat>(action.data()) - fd).norm() / std::max(fd.norm(), 1.);
        if (!(error >= 0 && error <= 2e-5)) {
            std::cerr << "Direction check failed case=" << test << " error=" << error << "\n";
            return 1;
        }
        std::cout << "case=" << test << " branch=" << expected << " rel_error=" << error << "\n";
    }
    return 0;
}
