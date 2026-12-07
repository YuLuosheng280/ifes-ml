#pragma once
#include "linalg/boundary.hpp"

/**
 * @file thermal_solve.hpp
 * @brief 热学线性系统（FGMRES + Jacobi）求解器封装，保留未消元基底并在每次准备时施加当前移动温度约束。
 */
namespace softwall {
// One solve layout per fixed mesh. The caller owns the unconstrained matrix and load.
class ThermalSolve {
public:
    explicit ThermalSolve(Mat base,bool assembled_constraints=false);
    ~ThermalSolve();
    ThermalSolve(const ThermalSolve&) = delete;
    ThermalSolve& operator=(const ThermalSolve&) = delete;
    void prepare(Mat base, Vec load, const std::vector<Prescribed>& temperature);
    KSPConvergedReason solve(Vec temperature);
    Mat matrix() const { return working; }
    Vec rhs() const { return load_; }
private:
    MPI_Comm comm;
    Mat working;
    Vec load_;
    KSP ksp;
    bool assembled_constraints;
};
}
