#include "linalg/thermal_solve.hpp"
#include "execution/backend.hpp"

/**
 * @file thermal_solve.cpp
 * @brief 热学线性系统（FGMRES + Jacobi）实现：从矩阵基底恢复工作副本、施加当前温度约束并求解增量。
 */
namespace softwall {
ThermalSolve::ThermalSolve(Mat base,bool assembled) : comm(PetscObjectComm((PetscObject)base)), assembled_constraints(assembled) {
    if(assembled_constraints) {
        PetscCallAbort(comm,PetscObjectReference((PetscObject)base));
        working=base;
    } else PetscCallAbort(comm, MatDuplicate(base, MAT_DO_NOT_COPY_VALUES, &working));
    PetscCallAbort(comm, MatCreateVecs(working, nullptr, &load_));
    PetscCallAbort(comm, KSPCreate(comm, &ksp));
    PetscCallAbort(comm, KSPSetOptionsPrefix(ksp, "thermal_"));
    PetscCallAbort(comm, KSPSetType(ksp, KSPFGMRES));
    PC pc;
    PetscCallAbort(comm, KSPGetPC(ksp, &pc));
    PetscCallAbort(comm, PCSetType(pc, cuda_backend ? "r19_cuda_jacobi" : PCJACOBI));
    PetscCallAbort(comm, KSPSetFromOptions(ksp));
}

void ThermalSolve::prepare(Mat base, Vec load, const std::vector<Prescribed>& temperature) {
    // MatZeroRowsColumns preserves the preallocated diagonal and coupling slots.
    PetscCallAbort(comm, VecCopy(load, load_));
    if(!assembled_constraints) {
        PetscCallAbort(comm, MatCopy(base, working, SAME_NONZERO_PATTERN));
        constrain(working, load_, temperature);
    }
    PetscCallAbort(comm, KSPSetOperators(ksp, working, working));
}

KSPConvergedReason ThermalSolve::solve(Vec temperature) {
    PetscCallAbort(comm, KSPSolve(ksp, load_, temperature));
    KSPConvergedReason reason;
    PetscCallAbort(comm, KSPGetConvergedReason(ksp, &reason));
    return reason;
}
ThermalSolve::~ThermalSolve() {
    PetscCallAbort(comm, KSPDestroy(&ksp));
    PetscCallAbort(comm, VecDestroy(&load_));
    PetscCallAbort(comm, MatDestroy(&working));
}
}
